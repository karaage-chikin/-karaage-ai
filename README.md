# Karaage AI (working title)

A private, original AI web app. The product identity, interface, conversation rules, settings, and orchestration are custom-built. Model inference is provided by replaceable external model runtimes; the project does not claim that the foundation models were trained from scratch.

## Project layout

- `index.html`, `styles.css`, `app.js`: browser application
- `worker/index.js`: private API for chat and image generation
- `worker/wrangler.toml`: Cloudflare Workers configuration

## Current architecture

- Frontend: static HTML/CSS/JavaScript
- Backend: Cloudflare Worker
- Text model: `@cf/zai-org/glm-4.7-flash`
- Image model: `@cf/black-forest-labs/flux-1-schnell`
- Chat history: browser local storage (this first version is local to one browser)
- Access: a private access token configured as a Worker secret

Cloudflare Workers AI currently documents a 10,000 Neurons/day free allocation. Chat and image generation consume the same daily allocation; this is a quota, not unlimited free usage. Check the current model catalog and pricing before increasing usage.

## Setup overview

1. Create a Cloudflare Worker and enable the Workers AI binding named `AI`.
2. Configure Worker secrets:
   - `APP_ACCESS_KEY`: a long, unique private access key. Do not commit it.
   - `APP_ORIGIN`: the exact origin serving this frontend, e.g. your GitHub Pages origin.
3. Deploy the Worker and copy its HTTPS URL.
4. Publish the repository's static frontend with GitHub Pages (Settings → Pages → Deploy from a branch → main → /(root)).
5. Open the site, enter the Worker URL and your access key in Settings, and save.

The Worker refuses requests without the access key and checks the configured frontend origin. This is a personal-use starting point, not a complete public multi-user authentication system. Do not share the access key.

## Important

- Never put Cloudflare API tokens or Worker secrets in frontend files or GitHub.
- The app's chat history is stored in the browser and is not synchronized between devices.
- Image outputs are generated on demand and can be downloaded; this starter does not upload them to a permanent image store.
- A model provider can be replaced later without redesigning the app's UI.
