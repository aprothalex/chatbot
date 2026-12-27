# ALEXi AI

A mobile-first AI workspace for science, mathematics and creative tools.

## Current features
- FastAPI backend with server-side API key handling.
- Concise chat using a limited recent context window and capped output tokens.
- Symbolic Mathematics Lab powered by SymPy, so supported calculations do not use AI tokens.
- Image generation through the OpenAI Images API.
- Responsive web interface and installable PWA assets.

Video generation is a placeholder. A separate video-provider API integration is still required.

## Deploy on Render
1. Create a new Web Service from this GitHub repository.
2. Use build command: `pip install -r requirements.txt`.
3. Use start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`.
4. Add `OPENAI_API_KEY` as a private environment variable in Render. Never commit it to GitHub or send it in chat.
5. Deploy and test the `/health` endpoint.

Optional variables:
- `OPENAI_MODEL`, default `gpt-4.1-mini`.
- `OPENAI_IMAGE_MODEL`, default `gpt-image-2.5-flare`.

## Android packaging
After deployment, paste the HTTPS Render service URL into https://www.pwabuilder.com/. Build and test the Android package. A release APK must be signed before distribution.

## API costs
API use is billed separately from ChatGPT subscriptions. Chat uses a short message window and capped output. Symbolic maths runs on the server without model tokens. Image generation has separate costs. Set a spending limit in the API platform.

## ALEXi's own model
This repository does not contain a newly trained foundation model. A realistic first step is to fine-tune an open-weight model on a curated science and engineering dataset, then evaluate it against test questions. Training a competitive foundation model from scratch requires substantial compute and funding.

## Before public launch
Add user authentication, persistent rate limits, per-user quotas, privacy controls, logging and abuse prevention. This repository is still a prototype and has not yet been deployed or tested in a live hosting environment.
