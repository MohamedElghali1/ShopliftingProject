# Shoplifting Detection System

A React, TypeScript and Tailwind CSS landing page with a local Python inference demo. The site uses Framer Motion, Recharts, Lucide and Simple Icons. The model, dataset, training code and existing notebooks stay outside this directory.

## Start the website

Use Node.js 24 with npm. From the repository root in PowerShell, run

```powershell
cd website
npm ci
npm run dev
```

Open [the local website](http://127.0.0.1:5173/). Vite prints the actual address if the port is busy. The project pages and interactive evaluation work without Python. For live inference, leave Vite running and use a second terminal.

## Local inference

From the repository root, use the Python environment described in the [project README](../README.md#local-setup-on-windows). It needs the existing project dependencies, including PyTorch and torchvision. No additional web framework is required.

```powershell
.\.venv\Scripts\python.exe -B website\api\server.py
```

On macOS or Linux, use `.venv/bin/python -B website/api/server.py`. The server listens on 127.0.0.1 port 8765. It uses the project's local `.venv/torch-cache` if present and TORCH_HOME is unset. The first model load may download the pretrained Kinetics-400 backbone through torchvision. Wait for the startup message, then select **Reconnect** in the demo or refresh the page.

Provide trusted checkpoints from the project. The first existing path wins.

| Relative to the repository root | Demo label |
| --- | --- |
| `data/mil-r3d18-stage2/best.pt` | Local stage 2 |
| `data/mil-r3d18-stage2-cpu/best.pt` | CPU pilot, an earlier one-epoch experiment with shared footage across splits |
| `data/mil-r3d18/best.pt` | Frozen encoder with a trained head |

The API loads the saved threshold from the checkpoint. It reports unavailable inference if no checkpoint exists or loading fails. Restart it after changing weights. A filename alone cannot confirm that a checkpoint produced the official results. The local pilot is a demonstration only. The [project training instructions](../README.md#train-and-validate-with-video-labels) describe obtaining weights from the dataset. Do not commit weights or clips.

Use a trusted MP4 you have permission to process. The demo accepts one video at a time, up to 50 MiB, 30 seconds, 120 fps and 2,073,600 pixels per frame. H.264 is recommended for browser preview. Selecting a file creates a browser preview. **Analyze clip** sends the file to the local API, which removes its temporary copy after the request. The API is intended for controlled local demos. Keep it on loopback and avoid exposing it to public uploads.

- `GET /api/status` returns availability and, when loaded, the model label and threshold.
- `POST /api/analyze` accepts raw MP4 bytes with content type `video/mp4`. It returns the peak score, review decision, start and end times in seconds, window count and model details.
- [The Python adapter](api/server.py) uses [the original loader](../src/model.py) and [demo](../src/demo.py) with two-second windows, one-second stride, tail coverage and the same threshold tolerance. This differs from the two-second evaluation stride. Model scores are uncalibrated. A person should review flagged clips, and a low score cannot rule out an incident.

## Build and check

From `website/`, run

```powershell
npm run build
npm run preview
```

The production files are in `dist/`. Vite preview normally listens at [127.0.0.1 on port 4173](http://127.0.0.1:4173/). Both Vite commands proxy `/api` to the Python server. A static deployment without an API shows the unavailable state. Fonts and the optimized illustrative store image are local. The generated hero and scan graphics illustrate clip analysis. The classifier does not produce person detections.

With Vite running, execute the browser checks in another terminal from `website/`. The suite uses installed Google Chrome through Playwright. Set CHROME_CHANNEL to `msedge` for Microsoft Edge.

```powershell
npm test
# Optional live upload using a training video, with the Python server running
$env:DEMO_CLIP = '../data/Dataset/Normal/Normal (1).mp4'
npm test
# To check the production preview instead
$env:BASE = 'http://127.0.0.1:4173/'
npm test
```

## Evidence and attribution

- [Dataset inspection](../docs/data_report.md), [grouped splits](../splits/README.md) and [training settings](../experiments.csv) describe the 182 staged MNNIT videos and corrected experiment.
- [Final test results](../docs/test_results.md), [validation analysis](../docs/error_analysis.md) and [model comparison](../docs/model_comparison.md) supply counts and ROC-AUC. [Results.tsx](src/Results.tsx) calculates accuracy, precision, recall and F1 from the confusion matrices. Official per-epoch accuracy and loss series are unavailable. Earlier logs used different splits.
- Author names and contributions summarize Git history. The site uses repository handles where appropriate.
- [MNNIT Shoplifting Dataset v1](https://data.mendeley.com/datasets/r3yjf35hzr/1) by Mohd. Aquib Ansari and Dushyant Kumar Singh, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The secondary evaluation uses the [UCF-Crime holdout](../experiments/ucf/README.md). No dataset media is bundled.
