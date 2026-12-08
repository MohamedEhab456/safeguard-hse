---
title: SafeGuard HSE
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# SafeGuard HSE — Industrial AI Compliance & Life-Safety Platform

**SafeGuard HSE** is an Event-Driven Industrial HSE, SOP, Security (`SEC`), and 24/7 Full-Frame Life-Safety monitoring system powered by YOLOv11/PPE/Weapon local detection, `GeminiFailoverManager` multi-key/multi-model verification, natural Arabic incident chat, and Fail-Safe IoT/PLC simulation.

## Included Quick Demo Scenarios (`prototype/demo_videos/`)
- **HSE & SOP (`demo_hse.mp4`)**: Warehouse forklift lanes, PPE helmet/vest compliance, and safety distance inspection.
- **Night Security (`demo_theft.mp4`)**: `[SEC]` intrusion & unauthorized cargo/carton removal without noisy PPE false positives.
- **Global 24/7 Life-Safety + IoT (`demo_fire.mp4`)**: Full-frame fire, smoke, fall, and collision monitoring with zero drawn zones required.

## Included Sample Policy PDFs (`prototype/sample_policies/`)
- `warehouse_hse_policy.pdf` — Warehouse & Forklift HSE/SOP clauses
- `night_security_policy.pdf` — Facility Security & Anti-Theft `[SEC]` clauses
- `emergency_fire_policy.pdf` — 24/7 Full-Frame Life-Safety & IoT clauses

## Hugging Face Spaces Secrets
Configure these in **Space Settings → Variables and secrets**:
- `GEMINI_API_KEYS` (comma-separated Gemini API keys for automatic failover)
- `TELEGRAM_BOT_TOKEN` *(optional)*
- `TELEGRAM_CHAT_ID` *(optional)*

## Local Run
```bash
pip install -r requirements.txt
python prototype/app.py
```
Then open `http://127.0.0.1:8000`.
