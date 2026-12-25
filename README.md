# live-build
LiveBuild - Project Agent to build web apps and publish them online instantly.

## How to deploy on a VPS

https://www.digitalocean.com/community/tutorials/how-to-serve-flask-applications-with-uwsgi-and-nginx-on-ubuntu-22-04

Nginx rejects uploads over 1 MB by default. To send screenshots in the chat, raise the limit in the site's `server` block:

```nginx
client_max_body_size 75M;
```

## Screenshots in the chat

Attach, paste or drop up to 10 screenshots (PNG, JPEG, WebP or GIF, 7 MB each) in the chatbox. The agent reads them with a vision model before writing code, and the images are also sent to the model that writes the code. The model chosen in Settings is used for this, or `OPENAI_MODEL` when none is chosen.

`deepseek-v4-pro` and `abliterated-model-large-v2` cannot read images. With those, set `OPENAI_VISION_MODEL` in `.env`: that OpenAI model reads the screenshots, and the chosen model writes the code from its report.

The images are sent to the provider of the model that reads them and are not saved on the server. The text report about them is kept in the project's memory.

## API documentation search

Before writing code, the agent asks the model whether the request needs API documentation. If it does, the agent searches DuckDuckGo, reads the best pages and gives them to the model. The reply lists the pages it read, or says when it could not read them. To use a specific page, paste its address in the message.

This adds one short model call to every request, with as little reasoning as the model allows. If there is no answer within 30 seconds (`API_DOCS_CHECK_TIMEOUT_SECONDS`), the build goes on without a search. Set `API_DOCS_SEARCH=0` in `.env` to turn it off.
