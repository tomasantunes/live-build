import hashlib
import hmac
import http.client
import importlib.util
import io
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from datetime import date, datetime
from hmac import compare_digest
from pathlib import Path

from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    send_from_directory,
    session,
    url_for,
)

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - dependency is declared in requirements.txt
    load_dotenv = None

from autocoder_framework.project_agent import (
    AgentBuildError,
    LOG_DIR,
    PROJECTS_DIR,
    PUBLISHED_DIR,
    active_project_app_backend,
    apply_agent_message,
    delete_project,
    list_projects,
    publish_project,
    project_app_backend,
    sanitize_project_name,
)

import shared_access
from autocoder_framework import model_settings
from autocoder_framework.private_files import load_or_create_secret, restrict_to_owner
from autocoder_framework.screenshots import (
    MAX_CHAT_REQUEST_BYTES,
    MAX_SCREENSHOT_BYTES,
    MAX_SCREENSHOTS,
    ScreenshotError,
    read_screenshots,
)

try:
    from bson import ObjectId
    from pymongo import MongoClient
except ImportError:  # pragma: no cover - depends on local runtime
    ObjectId = None
    MongoClient = None


if load_dotenv:
    load_dotenv(Path(__file__).resolve().parent / ".env")

SESSION_COOKIE = "livebuild_session"
SESSION_SECRET_PATH = Path(__file__).resolve().parent / ".session_secret"


def _session_key():
    """Key that signs sessions. It includes the sign-in settings, so changing them signs everyone out."""
    secret = os.getenv("FLASK_SECRET_KEY") or load_or_create_secret(SESSION_SECRET_PATH)
    username = os.getenv("AUTH_USER", os.getenv("AUTH_USERNAME", ""))
    credentials = json.dumps([username, os.getenv("AUTH_PASSWORD", "")])
    return hmac.new(secret.encode("utf-8"), credentials.encode("utf-8"), hashlib.sha256).digest()


for private_path in (model_settings.SETTINGS_PATH, shared_access.STORE_PATH):
    restrict_to_owner(private_path)


def _env_flag(name):
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


app = Flask(__name__)
app.secret_key = _session_key()
app.config.update(
    # Not Flask's default name, which published apps with their own sessions use.
    SESSION_COOKIE_NAME=SESSION_COOKIE,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=_env_flag("SESSION_COOKIE_SECURE"),
    MAX_CONTENT_LENGTH=MAX_CHAT_REQUEST_BYTES,
)
_backend_cache = {}
_mongo_client = None
_chat_jobs = {}
_chat_jobs_lock = threading.Lock()
CHAT_JOBS_DIR = LOG_DIR / "chat_jobs"
SCREENSHOTS_ONLY_MESSAGE = "Look at the attached screenshots of the app and fix the problems they show."


# Failed sign-ins allowed per address before it has to wait. Counted per worker process.
MAX_LOGIN_FAILURES = 10
LOGIN_FAILURE_WINDOW_SECONDS = 300
_login_failures = {}
_login_failures_lock = threading.Lock()


def _login_blocked():
    cutoff = time.monotonic() - LOGIN_FAILURE_WINDOW_SECONDS
    with _login_failures_lock:
        recent = [moment for moment in _login_failures.get(request.remote_addr, []) if moment > cutoff]
        return len(recent) >= MAX_LOGIN_FAILURES


def _record_login_failure():
    now = time.monotonic()
    cutoff = now - LOGIN_FAILURE_WINDOW_SECONDS
    with _login_failures_lock:
        for address in [key for key, moments in _login_failures.items() if moments[-1] <= cutoff]:
            del _login_failures[address]
        moments = _login_failures.setdefault(request.remote_addr, [])
        moments.append(now)
        del moments[:-MAX_LOGIN_FAILURES]


def _same_text(left, right):
    # compare_digest only accepts non-ASCII text as bytes.
    return compare_digest(left.encode("utf-8", "replace"), right.encode("utf-8", "replace"))


@app.before_request
def reject_cross_site_requests():
    """Stop other websites from using the signed-in user's browser to change things here."""
    if request.method in {"GET", "HEAD", "OPTIONS"}:
        return None

    fetch_site = request.headers.get("Sec-Fetch-Site")
    if fetch_site:
        allowed = fetch_site in {"same-origin", "none"}
    else:
        # Browsers leave Sec-Fetch-Site out on plain HTTP. Tools such as curl send neither header.
        origin = request.headers.get("Origin")
        hosts = {request.host.lower(), request.headers.get("X-Forwarded-Host", request.host).lower()}
        allowed = not origin or urllib.parse.urlparse(origin).netloc.lower() in hosts
    if allowed:
        return None
    return jsonify({"ok": False, "error": "Requests from other websites are not allowed."}), 403


@app.after_request
def add_security_headers(response):
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    return response


@app.before_request
def require_authentication():
    if request.endpoint in {"login", "login_submit", "logout", "static"}:
        return None

    if not _auth_configured():
        return _auth_setup_required()

    if _is_authenticated():
        return None
    if request.authorization and request.authorization.type == "basic":
        if _login_blocked():
            return jsonify({"ok": False, "error": "Too many failed sign-ins. Try again in a few minutes."}), 429
        if _has_valid_basic_auth():
            return None
        _record_login_failure()

    allowed_apps = _current_guest_apps()
    if allowed_apps is not None:
        return _guard_guest_request(allowed_apps)

    return _auth_required_response()


GUEST_APP_ENDPOINTS = {"serve_published_app", "serve_published_asset", "serve_app_backend"}


def _current_guest_apps():
    """Apps the signed-in guest may access, or None when the session is not a valid guest."""
    if session.get("role") != "guest":
        return None
    apps = shared_access.guest_apps(session.get("auth_user", ""), session.get("guest_stamp"))
    if apps is None:
        session.clear()
    return apps


def _guard_guest_request(allowed_apps):
    if request.endpoint == "index":
        return render_template("guest.html", apps=sorted(allowed_apps), auth_user=session.get("auth_user"))

    if request.endpoint in GUEST_APP_ENDPOINTS:
        project_name = sanitize_project_name((request.view_args or {}).get("project_name", ""))
        if project_name in allowed_apps:
            return None
    elif request.endpoint == "proxy_active_published_app_api":
        backend = _published_app_backend_for_request(allow_active_fallback=False)
        if backend and backend["project_name"] in allowed_apps:
            return None

    if request.path.startswith("/api/"):
        return jsonify({"ok": False, "error": "You do not have access to this resource."}), 403
    return redirect(url_for("index"))


@app.get("/login")
def login():
    if _auth_configured() and (_is_authenticated() or _current_guest_apps() is not None):
        return redirect(_safe_next_url(request.args.get("next")))

    return render_template("login.html", auth_configured=_auth_configured())


@app.post("/login")
def login_submit():
    if not _auth_configured():
        return render_template("login.html", auth_configured=False), 503

    if _login_blocked():
        return (
            render_template(
                "login.html",
                auth_configured=True,
                error="Too many failed sign-ins. Try again in a few minutes.",
            ),
            429,
        )

    username = request.form.get("username", "")
    password = request.form.get("password", "")
    expected_user, expected_password = _auth_credentials()

    valid_user = _same_text(username, expected_user)
    valid_password = _same_text(password, expected_password)
    next_url = _safe_next_url(request.form.get("next") or request.args.get("next"))

    if valid_user and valid_password:
        session.clear()
        session["authenticated"] = True
        session["role"] = "owner"
        session["auth_user"] = expected_user
        return redirect(next_url)

    if username != expected_user and shared_access.verify_guest(username, password):
        session.clear()
        session["role"] = "guest"
        session["auth_user"] = username
        session["guest_stamp"] = shared_access.session_stamp(username)
        return redirect(next_url)

    _record_login_failure()
    return (
        render_template(
            "login.html",
            auth_configured=True,
            error="Invalid user or password.",
            username=username,
        ),
        401,
    )


@app.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.get("/")
def index():
    return render_template(
        "index.html",
        projects=list_projects(),
        auth_user=session.get("auth_user"),
        max_screenshots=MAX_SCREENSHOTS,
        max_screenshot_bytes=MAX_SCREENSHOT_BYTES,
    )


@app.get("/analytics")
def analytics():
    return render_template(
        "analytics.html",
        projects=list_projects(),
        auth_user=session.get("auth_user"),
        analytics=_analytics_snapshot(),
    )


@app.get("/settings")
def settings():
    saved = model_settings.load_settings()
    return render_template(
        "settings.html",
        projects=list_projects(),
        auth_user=session.get("auth_user"),
        models=list(model_settings.MODEL_CHOICES),
        provider_labels={
            name: model_settings.PROVIDER_LABELS[choice["provider"]]
            for name, choice in model_settings.MODEL_CHOICES.items()
        },
        text_only_models=[
            name for name, choice in model_settings.MODEL_CHOICES.items() if choice.get("text_only")
        ],
        selected_model=saved["model"],
        saved_keys={name: model_settings.masked_key(key) for name, key in saved["api_keys"].items()},
    )


@app.post("/api/settings")
def save_settings():
    payload = request.get_json(silent=True) or {}
    model = str(payload.get("model") or "").strip()
    api_keys = payload.get("api_keys") if isinstance(payload.get("api_keys"), dict) else {}
    remove_keys = payload.get("remove_keys") if isinstance(payload.get("remove_keys"), list) else []

    try:
        saved = model_settings.save_settings(model, api_keys, [str(name) for name in remove_keys])
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except OSError as exc:
        return jsonify({"ok": False, "error": f"Could not save settings: {exc}"}), 500

    return jsonify(
        {
            "ok": True,
            "model": saved["model"],
            "saved_keys": {name: model_settings.masked_key(key) for name, key in saved["api_keys"].items()},
        }
    )


def _auth_credentials():
    username = os.getenv("AUTH_USER", os.getenv("AUTH_USERNAME", "")).strip()
    password = os.getenv("AUTH_PASSWORD", "")
    return username, password


def _auth_configured():
    username, password = _auth_credentials()
    return bool(username and password)


def _is_authenticated():
    """True only for the owner session; guests are handled by _current_guest_apps()."""
    expected_user, _ = _auth_credentials()
    return bool(
        session.get("authenticated")
        and session.get("role", "owner") == "owner"
        and session.get("auth_user") == expected_user
    )


def _has_valid_basic_auth():
    auth = request.authorization
    if not auth:
        return False

    expected_user, expected_password = _auth_credentials()
    valid_user = _same_text(auth.username or "", expected_user)
    valid_password = _same_text(auth.password or "", expected_password)
    return valid_user and valid_password


def _auth_required_response():
    if request.path.startswith("/api/"):
        response = jsonify({"ok": False, "error": "Authentication required."})
        response.status_code = 401
        response.headers["WWW-Authenticate"] = 'Basic realm="Live Build"'
        return response

    return redirect(url_for("login", next=request.full_path if request.query_string else request.path))


def _auth_setup_required():
    message = "Authentication is not configured. Define AUTH_USER and AUTH_PASSWORD in .env."
    if request.path.startswith("/api/"):
        return jsonify({"ok": False, "error": message}), 503

    return render_template("login.html", auth_configured=False), 503


def _safe_next_url(next_url):
    if not next_url:
        return url_for("index")

    parsed = urllib.parse.urlparse(next_url)
    if parsed.netloc or parsed.scheme or not next_url.startswith("/"):
        return url_for("index")

    if next_url.startswith("//"):
        return url_for("index")

    return next_url


@app.post("/api/chat")
def chat():
    """Accepts JSON, or multipart form data when screenshots are attached."""
    if (request.content_length or 0) > MAX_CHAT_REQUEST_BYTES:
        return jsonify({"ok": False, "error": "The attached screenshots are too large."}), 413

    payload = request.form if request.mimetype == "multipart/form-data" else request.get_json(silent=True) or {}
    project_name = sanitize_project_name(payload.get("project_name", ""))
    message = (payload.get("message") or "").strip()
    try:
        screenshots = read_screenshots(request.files.getlist("screenshots"))
    except ScreenshotError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    if screenshots and (error := model_settings.screenshots_error()):
        return jsonify({"ok": False, "error": error}), 400
    if screenshots and not message:
        message = SCREENSHOTS_ONLY_MESSAGE

    if not project_name:
        return jsonify({"ok": False, "error": "Write an app name first."}), 400
    if not message:
        return jsonify({"ok": False, "error": "Write what you want the agent to build or edit."}), 400

    job_id = uuid.uuid4().hex
    _create_chat_job(
        {
            "id": job_id,
            "ok": True,
            "status": "queued",
            "project_name": project_name,
            "created_at": datetime.utcnow().isoformat() + "Z",
        }
    )

    thread = threading.Thread(
        target=_run_chat_job,
        args=(job_id, project_name, message, screenshots),
        daemon=True,
    )
    thread.start()

    return jsonify({"ok": True, "job_id": job_id, "status": "queued"}), 202


@app.get("/api/chat/<job_id>")
def chat_job(job_id):
    job = _read_chat_job(job_id)

    if not job:
        return jsonify({"ok": False, "error": "Chat job not found."}), 404

    return jsonify(job)


@app.post("/api/publish")
def publish():
    payload = request.get_json(silent=True) or {}
    project_name = sanitize_project_name(payload.get("project_name", ""))

    if not project_name:
        return jsonify({"ok": False, "error": "Write an app name first."}), 400

    try:
        result = publish_project(project_name)
    except AgentBuildError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Unexpected publish error: {exc}"}), 500

    return jsonify({"ok": True, **result})


@app.post("/api/delete")
def delete():
    payload = request.get_json(silent=True) or {}
    project_name = sanitize_project_name(payload.get("project_name", ""))

    if not project_name:
        return jsonify({"ok": False, "error": "Write an app name first."}), 400

    try:
        result = delete_project(project_name)
    except AgentBuildError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Unexpected delete error: {exc}"}), 500

    shared_access.remove_app_everywhere(project_name)
    return jsonify({"ok": True, **result})


def _share_payload():
    payload = request.get_json(silent=True) or {}
    project_name = sanitize_project_name(payload.get("project_name", ""))
    username = (payload.get("username") or "").strip()
    return payload, project_name, username


def _share_state(project_name):
    guests = shared_access.list_guests()
    return {
        "project_name": project_name,
        "shared_with": [guest["username"] for guest in guests if project_name in guest["apps"]],
        "guests": guests,
    }


@app.get("/api/share/<project_name>")
def share_status(project_name):
    project_name = sanitize_project_name(project_name)
    if not project_name:
        return jsonify({"ok": False, "error": "Invalid project name."}), 400
    return jsonify({"ok": True, **_share_state(project_name)})


@app.post("/api/share")
def share():
    """Create a new guest for the app, or grant the app to an existing guest."""
    _, project_name, username = _share_payload()
    if not project_name:
        return jsonify({"ok": False, "error": "Write an app name first."}), 400
    if not (PUBLISHED_DIR / project_name / "index.html").exists():
        return jsonify({"ok": False, "error": "Publish this app before sharing it."}), 400

    password = None
    if username:
        if not shared_access.grant_app(username, project_name):
            return jsonify({"ok": False, "error": "That user no longer exists."}), 404
    else:
        owner_user, _ = _auth_credentials()
        username, password = shared_access.create_guest(project_name, reserved_usernames={owner_user})

    return jsonify(
        {
            "ok": True,
            "username": username,
            "password": password,
            "login_url": url_for("login", _external=True),
            "app_url": url_for("serve_published_app", project_name=project_name, _external=True) + "/",
            **_share_state(project_name),
        }
    )


@app.post("/api/share/reset-password")
def share_reset_password():
    _, project_name, username = _share_payload()
    password = shared_access.reset_password(username)
    if password is None:
        return jsonify({"ok": False, "error": "That user no longer exists."}), 404
    return jsonify({"ok": True, "username": username, "password": password, **_share_state(project_name)})


@app.post("/api/share/revoke")
def share_revoke():
    _, project_name, username = _share_payload()
    if not project_name or not username:
        return jsonify({"ok": False, "error": "Missing app or user."}), 400
    shared_access.revoke_app(username, project_name)
    return jsonify({"ok": True, **_share_state(project_name)})


@app.get("/api/download/<project_name>")
def download_project(project_name):
    project_name = sanitize_project_name(project_name)
    if not project_name:
        return jsonify({"ok": False, "error": "Invalid project name."}), 400

    source = PROJECTS_DIR / project_name
    if not source.exists():
        source = PUBLISHED_DIR / project_name
    if not source.exists():
        return jsonify({"ok": False, "error": "This project does not exist."}), 404

    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for path in sorted(source.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            zip_file.write(path, path.relative_to(source).as_posix())

    archive.seek(0)
    return send_file(
        archive,
        mimetype="application/zip",
        as_attachment=True,
        download_name=f"{project_name}.zip",
    )


@app.route("/api/apps/<project_name>", defaults={"api_path": ""}, methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
@app.route("/api/apps/<project_name>/", defaults={"api_path": ""}, methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
@app.route("/api/apps/<project_name>/<path:api_path>", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
def serve_app_backend(project_name, api_path):
    project_name = sanitize_project_name(project_name)
    if not project_name:
        return jsonify({"ok": False, "error": "Invalid project name."}), 400

    try:
        # Guests only reach what was published, never the draft being edited.
        backend = _load_project_backend(project_name, allow_draft=session.get("role") != "guest")
    except FileNotFoundError:
        return jsonify({"ok": False, "error": "This app has no backend.py."}), 404
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Could not load backend.py: {exc}"}), 500

    handler = getattr(backend, "handle_request", None)
    if not callable(handler):
        return jsonify({"ok": False, "error": "backend.py must define handle_request(...)."}), 500

    try:
        result = handler(
            path=(api_path or "").strip("/"),
            method=request.method,
            data=request.get_json(silent=True),
            query=request.args.to_dict(flat=False),
            db=_mongo_database(project_name),
            headers=dict(_headers_for_app()),
        )
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Backend error: {exc}"}), 500

    return _json_response(result)


@app.route("/api/<path:api_path>", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
def proxy_active_published_app_api(api_path):
    backend = _published_app_backend_for_request(allow_active_fallback=session.get("role") != "guest")
    if not backend:
        return jsonify({"ok": False, "error": "No published Python app backend is running."}), 404

    query = request.query_string.decode("utf-8")
    target_url = f"{backend['base_url']}/api/{urllib.parse.quote(api_path)}"
    if query:
        target_url += f"?{query}"

    headers = {
        key: value
        for key, value in _headers_for_app()
        if key.lower() not in {"host", "content-length", "connection"}
    }
    proxy_request = urllib.request.Request(
        target_url,
        data=request.get_data() if request.method not in {"GET", "HEAD"} else None,
        headers=headers,
        method=request.method,
    )

    try:
        with _app_opener.open(proxy_request, timeout=30) as proxy_response:
            body = proxy_response.read()
            return _proxy_response(body, proxy_response.status, proxy_response.headers)
    except urllib.error.HTTPError as exc:
        body = exc.read()
        return _proxy_response(body, exc.code, exc.headers)
    except (OSError, http.client.HTTPException) as exc:
        return jsonify(
            {
                "ok": False,
                "error": f"Published app backend is not reachable: {getattr(exc, 'reason', None) or exc}",
                "project_name": backend["project_name"],
            }
        ), 502


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """Hand redirects to the browser: following them here would let an app link reach internal services."""

    def redirect_request(self, *args, **kwargs):
        return None


_app_opener = urllib.request.build_opener(_NoRedirects)


def _headers_for_app():
    """Request headers for a generated app, without the credentials that sign in to the builder."""
    headers = []
    for key, value in request.headers.items():
        if key.lower() == "authorization" and value.strip().lower().startswith("basic"):
            continue
        if key.lower() == "cookie":
            cookies = [part.strip() for part in value.split(";")]
            value = "; ".join(part for part in cookies if part.split("=", 1)[0].strip() != SESSION_COOKIE)
            if not value:
                continue
        headers.append((key, value))
    return headers


def _published_app_backend_for_request(allow_active_fallback=True):
    referrer = request.referrer or ""
    path = urllib.parse.urlparse(referrer).path
    prefix = "/apps/"
    if path.startswith(prefix):
        project_name = sanitize_project_name(path[len(prefix):].split("/", 1)[0])
        if project_name:
            backend = project_app_backend(project_name)
            if backend:
                return backend

    if not allow_active_fallback:
        return None
    return active_project_app_backend()


@app.get("/apps/<project_name>")
@app.get("/apps/<project_name>/")
def serve_published_app(project_name):
    project_name = sanitize_project_name(project_name)
    if not project_name:
        return redirect(url_for("index"))
    return send_from_directory(PUBLISHED_DIR / project_name, "index.html")


@app.get("/apps/<project_name>/<path:asset_path>")
def serve_published_asset(project_name, asset_path):
    project_name = sanitize_project_name(project_name)
    if not project_name or _is_private_asset(asset_path):
        abort(404)
    return send_from_directory(PUBLISHED_DIR / project_name, asset_path)


PRIVATE_ASSET_SUFFIXES = (".py", ".pyc", ".db", ".sqlite", ".sqlite3", ".db-wal", ".sqlite-wal", ".sqlite3-wal")


def _is_private_asset(asset_path):
    """Backend source, databases and hidden files live next to the public files of an app."""
    parts = asset_path.replace("\\", "/").lower().split("/")
    return any(part.startswith(".") for part in parts) or parts[-1].endswith(PRIVATE_ASSET_SUFFIXES)


def _load_project_backend(project_name, allow_draft=True):
    backend_path = PUBLISHED_DIR / project_name / "backend.py"
    if allow_draft and not backend_path.exists():
        backend_path = PROJECTS_DIR / project_name / "backend.py"
    if not backend_path.exists():
        raise FileNotFoundError(backend_path)

    stat = backend_path.stat()
    cache_key = str(backend_path.resolve())
    cached = _backend_cache.get(cache_key)
    if cached and cached["mtime"] == stat.st_mtime:
        return cached["module"]

    module_name = f"generated_backend_{project_name.replace('-', '_')}_{int(stat.st_mtime)}"
    spec = importlib.util.spec_from_file_location(module_name, backend_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _backend_cache[cache_key] = {"mtime": stat.st_mtime, "module": module}
    return module


def _mongo_database(project_name):
    global _mongo_client
    if MongoClient is None:
        raise RuntimeError("pymongo is not installed in this Python environment.")

    if _mongo_client is None:
        uri = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
        _mongo_client = MongoClient(uri, serverSelectionTimeoutMS=2000)

    db_name = "live_build_" + project_name.replace("-", "_")
    return _mongo_client[db_name]


def _analytics_snapshot():
    projects = set(list_projects())
    if PUBLISHED_DIR.exists():
        projects.update(path.name for path in PUBLISHED_DIR.iterdir() if path.is_dir())

    mongo = {
        "database_count": 0,
        "total_records": 0,
        "databases": [],
        "error": None,
    }

    if MongoClient is None:
        mongo["error"] = "pymongo is not installed in this Python environment."
        return {"app_count": len(projects), "mongo": mongo}

    try:
        uri = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
        client = MongoClient(uri, serverSelectionTimeoutMS=2000)
        client.admin.command("ping")
        database_names = sorted(client.list_database_names())
    except Exception as exc:
        mongo["error"] = f"MongoDB is not reachable: {exc}"
        return {"app_count": len(projects), "mongo": mongo}

    try:
        for database_name in database_names:
            database = client[database_name]
            database_total = 0
            collections = []
            try:
                collection_names = sorted(database.list_collection_names())
            except Exception as exc:
                collections.append(
                    {
                        "name": "Collections unavailable",
                        "record_count": None,
                        "error": str(exc),
                    }
                )
                collection_names = []

            for collection_name in collection_names:
                collection = database[collection_name]
                collection_record_count = None
                collection_error = None
                try:
                    collection_record_count = collection.count_documents({})
                    database_total += collection_record_count
                except Exception as exc:
                    collection_error = str(exc)

                collections.append(
                    {
                        "name": collection_name,
                        "record_count": collection_record_count,
                        "error": collection_error,
                    }
                )

            mongo["databases"].append(
                {
                    "name": database_name,
                    "collection_count": len(collection_names),
                    "record_count": database_total,
                    "collections": collections,
                }
            )
            mongo["total_records"] += database_total
    finally:
        client.close()

    mongo["database_count"] = len(mongo["databases"])
    return {"app_count": len(projects), "mongo": mongo}


def _run_chat_job(job_id, project_name, message, screenshots):
    _update_chat_job(job_id, status="running")
    try:
        result = apply_agent_message(
            project_name,
            message,
            on_progress=lambda text: _update_chat_job(job_id, progress=text),
            screenshots=screenshots,
        )
    except AgentBuildError as exc:
        _update_chat_job(job_id, ok=False, status="failed", error=str(exc))
    except Exception as exc:
        _update_chat_job(job_id, ok=False, status="failed", error=f"Unexpected agent error: {exc}")
    else:
        _update_chat_job(job_id, status="completed", result=result)


def _create_chat_job(job):
    with _chat_jobs_lock:
        _chat_jobs[job["id"]] = job
        _write_chat_job(job)


def _read_chat_job(job_id):
    if not job_id or not all(char.isalnum() for char in job_id):
        return None

    with _chat_jobs_lock:
        job = _chat_jobs.get(job_id)
        if job:
            return job

    path = _chat_job_path(job_id)
    if not path.exists():
        return None

    try:
        job = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    with _chat_jobs_lock:
        _chat_jobs[job_id] = job
    return job


def _update_chat_job(job_id, **changes):
    with _chat_jobs_lock:
        job = _chat_jobs.get(job_id)
        if not job:
            path = _chat_job_path(job_id)
            if not path.exists():
                return
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return
            _chat_jobs[job_id] = job
        job.update(changes)
        job["updated_at"] = datetime.utcnow().isoformat() + "Z"
        _write_chat_job(job)


def _write_chat_job(job):
    CHAT_JOBS_DIR.mkdir(parents=True, exist_ok=True)
    path = _chat_job_path(job["id"])
    temp_path = path.with_suffix(".tmp")
    temp_path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp_path, path)


def _chat_job_path(job_id):
    return CHAT_JOBS_DIR / f"{job_id}.json"


def _proxy_response(body, status, headers):
    response_headers = []
    for key, value in headers.items():
        if key.lower() in {"connection", "content-encoding", "content-length", "transfer-encoding"}:
            continue
        # An app must not replace the builder's own session cookie.
        if key.lower() == "set-cookie" and value.split("=", 1)[0].strip() == SESSION_COOKIE:
            continue
        response_headers.append((key, value))
    return Response(body, status=status, headers=response_headers)


def _json_response(result):
    status = 200
    headers = None
    body = result

    if isinstance(result, tuple):
        if len(result) == 2:
            body, status = result
        elif len(result) == 3:
            body, status, headers = result

    if body is None:
        return ("", status, headers or {})

    response = jsonify(_to_json_safe(body))
    response.status_code = status
    if headers:
        response.headers.update(headers)
    return response


def _to_json_safe(value):
    if ObjectId is not None and isinstance(value, ObjectId):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _to_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(item) for item in value]
    return value


if __name__ == "__main__":
    host = os.getenv("APP_HOST", "").strip() or "127.0.0.1"
    # The debugger runs any Python code sent to it, so it is never exposed to the network.
    debug = _env_flag("FLASK_DEBUG") and host in {"127.0.0.1", "localhost", "::1"}
    app.run(host=host, port=3000, debug=debug)
