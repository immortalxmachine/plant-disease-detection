# 🚀 Putting the demo online

**A project by ADHITHYAA PARAMASIVAM**

---

## Read this first: Hugging Face changed its rules

Around **July 2026**, Hugging Face made Docker Spaces a paid feature. The message
users now get is:

> *"Static Spaces are free for everyone, but hosting Gradio and Docker Spaces on
> free cpu-basic requires a PRO subscription."*

There was no announcement or changelog — people found out exactly the way you
did, by seeing a **Paid** badge appear on the Docker card. So nothing is wrong
with your account or your setup.

**Static Spaces are still free**, but "static" means no Python runs on the
server. That route would force the model into the visitor's browser, which
means publishing the weights — the opposite of what you asked for. So it's out.

That leaves two good paths. **Route A is free and recommended.**

| | **A — Render** | **B — Hugging Face PRO** |
|---|---|---|
| Cost | Free, no credit card | $9/month |
| Setup | ~15 min | ~10 min |
| Weights stay private | ✅ | ✅ |
| Cold start | 30–60 s after 15 min idle | none |
| URL | `your-app.onrender.com` | `huggingface.co/spaces/...` |

Both use the **same bundle** — `build_space.py` writes a `Dockerfile` *and* a
`render.yaml`, and `server.py` reads `$PORT`, so one image runs on either host.

---

## Step 0 — Build the bundle (both routes)

```bash
venv\Scripts\python.exe deploy\build_space.py
```

Creates `deploy/space/` (~36 MB). It **refuses to finish** if any `.pth` file
ended up inside.

---

## Step 1 — Put the weights in a private repo (both routes)

This is what stops people downloading your trained model. Do it before either route.

1. Create **two** tokens at <https://huggingface.co/settings/tokens> →
   **Create new token**. Use the **Write** / **Read** tabs — not Fine-grained,
   which is fiddlier than you need here.

   | Name | Token type | Used for |
   |---|---|---|
   | `deploy-push` | **Write** | the password when `git push` prompts you |
   | `space-read-weights` | **Read** | the `HF_TOKEN` secret on the host |

   Two rather than one because the deployed app only ever needs to *read* one
   private repo. A Write token there would, if ever leaked, let someone modify
   or delete every repo you own. A Read token cannot write anything.

   For the tightest version of token 2, use **Fine-grained** instead and grant
   only *Read access to contents of selected repos* → `plant-disease-weights`.
   Do that after step 2, since you select the repo by name.

   > ⚠️ Treat both like passwords. Never paste one into a screenshot, a chat, or
   > a commit. If one leaks, delete it on that page and make a new one.

2. Create the repo at <https://huggingface.co/new> :
   - **Model name**: `plant-disease-weights`
   - **Visibility**: **Private** ← the whole point
   - **Create model**

3. Upload the checkpoint: open the repo → **Files and versions** → **Add file**
   → **Upload files** → drag in `models/best_model.pth` → **Commit changes**.
   19 MB uploads fine through the browser.

4. **Verify it's private.** Open the repo URL in an incognito window. You should
   get **404**. If you can see the file, fix it under Settings → Change visibility.

---

# Route A — Render (free)

Render's free plan gives 512 MB RAM, 750 hours/month, and needs no credit card.
This app measures ~360 MB in use, so it fits — with modest headroom.

### A1. Put the bundle on GitHub

Render deploys from a Git repo. A **public** repo is fine: the weights are not
in it, and `.gitignore` blocks `*.pth` as a second line of defence.

Create an empty repo at <https://github.com/new> (no README), then:

```bash
cd deploy\space
git init
git add .
git commit -m "Multimodal plant disease detection demo"
git branch -M main
git remote add origin https://github.com/<your-github-username>/plant-disease-demo.git
git push -u origin main
```

### A2. Create the service

1. Sign up at <https://render.com> with your GitHub account.
2. **New +** → **Web Service** → connect the repo you just pushed.
3. Render reads `render.yaml` and fills most fields in. Confirm:
   - **Language / Runtime**: `Docker`
   - **Instance type**: **Free**
   - **Region**: Singapore is closest to India
4. **Create Web Service**.

### A3. Add the two environment variables

In the service → **Environment** → **Add Environment Variable**:

| Key | Value |
|---|---|
| `PDD_MODEL_REPO` | `<your-hf-username>/plant-disease-weights` |
| `HF_TOKEN` | the **`space-read-weights`** token (the Read one) |

Save. Render redeploys automatically.

First build takes **5–10 minutes** (installing PyTorch). Watch the **Logs** tab.
When you see `[engine] model ready on cpu`, you're live. 🎉

### About the cold start

Free services sleep after 15 minutes idle and take 30–60 s to wake. For a viva,
**open the page 2 minutes before you present** and it will be warm. If it ever
matters more, Render's paid instance ($7/month) never sleeps.

---

# Route B — Hugging Face with PRO

If you'd rather have no cold starts, PRO is $9/month at
<https://huggingface.co/pricing> and you can cancel after your presentation.

1. Subscribe to PRO.
2. Create the Space at <https://huggingface.co/new-space>:
   - **SDK**: **Docker** → **Blank**
   - **Hardware**: **CPU Basic**
   - **Visibility**: **Public**
3. Push:
   ```bash
   cd deploy\space
   git init
   git add .
   git commit -m "Multimodal plant disease detection demo"
   git branch -M main
   git remote add origin https://huggingface.co/spaces/<your-username>/plant-disease-detection
   git push -u origin main
   ```
   Username = your HF username, password = the **`deploy-push`** token.
4. Space → **Settings** → **Variables and secrets**:
   - **Variable** `PDD_MODEL_REPO` = `<your-username>/plant-disease-weights`
   - **Secret** `HF_TOKEN` = the **`space-read-weights`** token (the Read one)

> Don't pick **ZeroGPU**. It's built for Gradio apps using `@spaces.GPU`, not a
> custom web server, and this model is far too small to need a GPU — it runs in
> ~30 ms on a CPU.

---

## What visitors can and cannot do

**Can:** everything in the demo — the gallery, uploading their own leaf photos,
the environment sliders, image-only mode, the decision map.

**Cannot:** download `best_model.pth`. It isn't in the deployed repo, the
`/file` endpoint refuses any path outside the four allow-listed asset folders,
and the private weights repo returns 404 without your token.

### One honest caveat

You cannot make a model *impossible* to copy while still letting people query
it. Anyone who can send images and read predictions can, with enough queries,
train an imitation — this is called model extraction and it affects every hosted
ML service, commercial ones included. Your architecture is also already public
in `model.py`.

What the private repo genuinely prevents is the easy case: someone clicking
**Files** and walking off with your exact trained weights. For a student project
that's the realistic threat, and it's properly closed. If you want more, the next
steps are per-IP rate limiting and returning only the top-1 label instead of the
full probability vector — ask and I'll add them.

---

## Updating the site later

```bash
venv\Scripts\python.exe deploy\build_space.py
cd deploy\space
git add .
git commit -m "Update demo"
git push
```

Both hosts redeploy on push. The weights repo is untouched.

---

## Troubleshooting

**Render: "Out of memory" / exit code 137** — the free tier's 512 MB was
exceeded. `PDD_THREADS=1` is already set to keep the footprint down. If it still
happens, tell me and I'll trim the sweep grid from 441 points to 121, which cuts
peak memory noticeably.

**"Trained checkpoint not found"** — `PDD_MODEL_REPO` is missing or misspelled,
or `HF_TOKEN` isn't set. The secret name must be exactly `HF_TOKEN`.

**401 / 403 fetching weights** — the token lacks access to the private repo.
Confirm `HF_TOKEN` is the **Read** token created under the same account that
owns `plant-disease-weights`, and that the repo name matches `PDD_MODEL_REPO`
exactly.

**Build fails on `pip install torch`** — the Dockerfile already uses the CPU-only
wheel index. If it times out, just trigger a manual redeploy.

**Push rejected, "file too large"** — a `.pth` slipped into `deploy/space/`.
Delete it and re-run the build; the safety check should have caught it.

---

## Your local demo is unaffected

`START_DEMO.bat` still works exactly as before. Locally the app finds
`models/best_model.pth` on disk and never contacts Hugging Face.
