# 📡 HiveMind@home, GCP Cloud Command Deck & 🐝 La Ruche Community MoE Model Vault (`v2.6.0`)

> **Strictly Non-Monetary Compute-Reciprocity Charter (`0.00 EUR / 0.00 USD`):**
> All curated dataset shards, trained QLoRA domain experts, and merged Branch-Train-Mix (BTM) Sparse Mixture-of-Experts (MoE) checkpoints in **La Ruche** are 100% open-source and freely available to the community.

---

## 1. Permanent Public GCP Cloud Run Deployment & Cost Optimization (`$0.00/mo` Idle)

`HiveMind@home`, the **`La Ruche` Community MoE Model Vault**, and the **Federated AI Training & Sparse MoE Inference Gateway** are permanently deployed on **Google Cloud Run** (`gen-lang-client-0625573011`, `us-central1`) with automatic Google-managed TLS certificates and public DNS:

- **Primary Public HTTPS DNS URL:** [`https://hivemind-at-home-ruche-cfhmhmvv5a-uc.a.run.app`](https://hivemind-at-home-ruche-cfhmhmvv5a-uc.a.run.app)
- **Canonical Regional Cloud Run DNS URL:** [`https://hivemind-at-home-ruche-1003063861791.us-central1.run.app`](https://hivemind-at-home-ruche-1003063861791.us-central1.run.app)
- **SocrateAI GCP Low-Cost Cloud Storage (`La Ruche` Pretrained MoE Buckets):**
  - **Public `La Ruche` GCS Bucket (`us-central1` Standard Always-Free Tier):** `gs://socrateai-hivemind-la-ruche-vault`
  - **Direct Public HTTPS GCS Model URL:** [`https://storage.googleapis.com/socrateai-hivemind-la-ruche-vault/community_moe_release/hivemind_la_ruche_community_moe.safetensors`](https://storage.googleapis.com/socrateai-hivemind-la-ruche-vault/community_moe_release/hivemind_la_ruche_community_moe.safetensors)
  - **Direct Public HTTPS GCS Manifest URL:** [`https://storage.googleapis.com/socrateai-hivemind-la-ruche-vault/community_moe_release/ruche_manifest.json`](https://storage.googleapis.com/socrateai-hivemind-la-ruche-vault/community_moe_release/ruche_manifest.json)
  - **SocrateAI DataLake Mirror URI:** `gs://socrateai-datalake-gen-lang-client-0625573011/hivemind_la_ruche_vault`
- **Scale-to-Zero Cost Optimization (`OPTIMAL_SCALE_TO_ZERO_AND_SPOT_ONLY`):**
  - `--min-instances=0 --max-instances=2 --cpu=1 --memory=512Mi --cpu-throttling`
  - **Idle Monthly Cost:** **`$0.00 USD / month`** (scales to `0` containers when idle; CPU is throttled outside active HTTP requests and covered by the GCP Cloud Run Always-Free Tier of 2M requests / 180,000 vCPU-s / 360,000 GiB-s per month).
  - **Container Footprint:** Ultra-lean `python:3.12-slim` + `numpy` + `safetensors` (`safe_open`) + `fastapi` (`1.4 MB` source & `.safetensors` context, `< 90 MiB` resident RAM, `< 1s` cold start).
  - **Fleet-Wide GCP Cost Audit:** All 30 Cloud Run services in `gen-lang-client-0625573011` enforce `minScale=0`, non-active workstation VMs (`xavuntu-desktop-1791007070`, `instance-20260624-120009`) are `TERMINATED` (`$0` compute), and active GPU compute uses `SPOT` preemption (`socreateai-agora-hermes-node1`).

---

## 2. End-User Public HTTPS API: Retrieve `La Ruche` MoE, Run Inference & Join Federated Training

### A. Retrieve the Merged 8-Domain Community MoE Model (`.safetensors`) over HTTPS
```bash
# 1. Inspect the La Ruche Community MoE Manifest
curl -sL https://hivemind-at-home-ruche-cfhmhmvv5a-uc.a.run.app/api/la-ruche/manifest | jq .

# 2. Download the merged 8-domain Community BTM Sparse MoE weights (661,688 bytes)
curl -fSL https://hivemind-at-home-ruche-cfhmhmvv5a-uc.a.run.app/api/la-ruche/download/community-moe.safetensors \
  -o hivemind_la_ruche_community_moe.safetensors

# 3. Verify the SHA-256 cryptographic digest (expected: aadd48b8164b440c0eedf63865a2a46a87b07d1609d7e01275e14add7aeeb485)
sha256sum hivemind_la_ruche_community_moe.safetensors

# 4. Download any individual Honeycomb Cell (Alvéole) QLoRA expert (e.g. code_python, formal_lean4, physics_sim)
curl -fSL https://hivemind-at-home-ruche-cfhmhmvv5a-uc.a.run.app/api/la-ruche/download/cell/code_python \
  -o alveole_code_python.safetensors
```

### B. Run Live Top-2 Sparse MoE Inference (`SigmaMoE-PeriLN + ThreeTierHotColdHierarchy`)
```bash
# Native HiveMind Sparse MoE Inference API
curl -sX POST https://hivemind-at-home-ruche-cfhmhmvv5a-uc.a.run.app/api/v1/moe/inference \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Optimize a PyTorch tensor kernel and prove Lean 4 formal theorem soundness", "top_k": 2}' | jq .

# OpenAI-Compatible Chat Completions API (/v1/chat/completions)
curl -sX POST https://hivemind-at-home-ruche-cfhmhmvv5a-uc.a.run.app/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "hivemind-la-ruche-moe-v2.6",
    "messages": [{"role": "user", "content": "Simulate symplectic Hamiltonian astrophysics orbit and E8 lattice wire quantization in Rust QUIC"}],
    "top_k": 2
  }' | jq .
```

### C. Participate in Federated AI Training (Request Workunit Lease & Submit Outer Delta)
```bash
# 1. Request a signed federated QLoRA / DiLoCo training workunit lease
curl -sX POST https://hivemind-at-home-ruche-cfhmhmvv5a-uc.a.run.app/api/v1/federated/workunit/request \
  -H "Content-Type: application/json" \
  -d '{"contributor_handle": "@community-gpu-node", "hardware_device": "NVIDIA RTX 5060 (8GB VRAM)", "preferred_domain": "code_python"}' | jq .

# 2. Submit trained rank-4 QLoRA outer delta for Two-Statistic Spot-Check & Quorum Admission
curl -sX POST https://hivemind-at-home-ruche-cfhmhmvv5a-uc.a.run.app/api/v1/federated/workunit/submit \
  -H "Content-Type: application/json" \
  -d '{
    "workunit_id": "WU-S10-CODE_PYTHON-0001",
    "lease_id": "LEASE-DEMO",
    "lease_version_tag": 1,
    "contributor_handle": "@community-gpu-node",
    "domain_name": "code_python",
    "wire_codec": "e8_2bit",
    "train_nll_before": 5.53,
    "train_nll_after": 5.14,
    "holdout_nll_before": 5.49,
    "holdout_nll_after": 5.31
  }' | jq .
```

---

## 3. Architecture: From Distributed Dataset Mining to `La Ruche` Community MoE

Project HiveMind (`v2.6.0`) unifies three community pillars into a single 1-command workflow:

1. **⛏️ Distributed Scientific Dataset Mining Campaign (`CAMP-S10-RUCHE-DATASET-MINING` / `src/hivemind/data/dataset_mining_campaign.py`)**:
   - Curates, deduplicates (exact normalized string check + cross-split 4-gram Jaccard verification), and computes Shannon byte entropy across the **8 HiveMind Specialist Domains**:
     - `code_python` (`@xaviercallens`)
     - `math_reasoning` (`@clark719664`)
     - `physics_sim` (`@radialmonster`)
     - `systems_rust` (`@pedromineo`)
     - `cyber_sec` (`@xaviercallens`)
     - `bio_med` (`@clark719664`)
     - `general_chat` (`@radialmonster`)
     - `formal_lean4` (`@pedromineo`)
   - Pins every dataset shard into `ContentAddressedSwarmStore` (`cid://sha256/...`) and leases each shard to a GPU contributor via **Heartbeat-Backed CAS Data Shard Leasing (`HM-S9-06`)** with zero duplicate shard commits (`Theorem 124`).
   - Trains real byte-tokenized `Qwen2` QLoRA/LoRA adapters on GPU (`cuda` when available, deterministic CPU fallback) and compresses outer pseudo-gradient deltas via **Conway-Sloane Gosset $E_8$ 2-Bit Lattice Quantization (`HM-S10-01`)**.

2. **🐝 `La Ruche` ("The Beehive") Community MoE Model Vault (`src/hivemind/swarm/la_ruche_vault.py`)**:
   - Organized as 8 hexagonal **Honeycomb Cells (`Alvéoles`, `ALVEOLE-01`..`ALVEOLE-08`)** in axial Conway-Sloane $A_2$ lattice coordinates `(q, r)` surrounding the central **Sigma-MoE + 3-Tier Hot/Cold Router Core (`(0, 0)`)**.
   - **Gatekeeper Verification**: Every contributed QLoRA adapter must pass finite-tensor checks (`torch.isfinite`), non-zero Frobenius norm checks, SVD spectral energy analysis (`project_lora_rank_svd_with_report`), and a strict **Holdout Perplexity Improvement Gate** (`holdout_nll_after < holdout_nll_before`) before entering **La Ruche**.
   - **Community BTM Sparse MoE Assembly & Release**: Merges all 8 verified Honeycomb Cells into a single `UpcycledSparseMoEModel` (`hivemind_la_ruche_community_moe.safetensors`), generates a Hugging Face Model Card (`README.md`) and `ruche_manifest.json`, and exposes a 1-line Python loader:
     ```python
     from hivemind.swarm.la_ruche_vault import load_community_moe_from_ruche

     moe_model, manifest = load_community_moe_from_ruche("artifacts/la_ruche_vault")
     ```

3. **📡 `HiveMind@home` SETI-Style & GCP Cloud Command Dashboard (`src/hivemind/boinc/hivemind_at_home_dashboard.py`)**:
   - **SETI@home Real-Time 60 FPS Spectrum & Lattice Waterfall Analyzer**: Visualizes the 8 specialist MoE frequency channels, Gosset $E_8$ (`12.66 dB` SQNR) & Conway-Sloane $A_2$ quantization envelopes, asynchronous $k$-of-$N$ DiLoCo quorum waves, and 5% two-statistic spot-check verification pulses (`95.36%` compute savings).
   - **GCP Cloud Control Plane + Local CUDA Telemetry**: Displays live status of the public Cloud Run gateway (`hivemind-at-home-ruche`), the GCP Cloud TPU VM (`gwenlaya-tpu-1`, `us-west4-a`, `v5litepod-1`, `READY`), the local CUDA node (`NVIDIA GeForce RTX 5060 Laptop GPU`, `8 GB VRAM`), the Season 9 & 10 GPU Campaign receipts (`CAMP-S9/S10 1..4`), and the **128/128 zero-`sorry` Lean 4 proof shield**.
   - **Interactive SVG Hexagonal Beehive (`La Ruche` Explorer) & Live Inference Console**: Click any hexagonal `Alvéole` cell to inspect or download its `.safetensors` weights, or run Top-2 Sparse MoE inference and federated workunit submissions directly in the browser.

---

## 4. Verification & Local Quickstart Commands

### Run the End-to-End Public GCP DNS Client Verification Suite
```bash
uv run python scripts/test_public_gcp_hivemind_client.py --url https://hivemind-at-home-ruche-cfhmhmvv5a-uc.a.run.app
```

### Run the Complete Dataset Mining, `La Ruche` Vault & `HiveMind@home` Dashboard Pipeline Locally
```bash
uv run python scripts/run_hivemind_at_home_and_ruche_campaign.py
```

---

## 🐝 Cyber-Bee 5-Screen Community Portal & Open-Source Website (`v2.6.0`)

- **Community Website (GitHub Pages)**: [https://xaviercallens.github.io/HiveMindatHome.github.io/](https://xaviercallens.github.io/HiveMindatHome.github.io/) ([`xaviercallens/HiveMindatHome.github.io`](https://github.com/xaviercallens/HiveMindatHome.github.io))
- **Live GCP Cloud Run Gateway**: [https://hivemind-at-home-ruche-cfhmhmvv5a-uc.a.run.app](https://hivemind-at-home-ruche-cfhmhmvv5a-uc.a.run.app)
- **Google Stitch MCP Design System**: Upgraded with the `Cyber-Honeycomb Supercluster` theme (Space Grotesk typography, JetBrains Mono telemetry, deep obsidian `#080d1e`/`#0e1324` surfaces, and neon amber `#fbbf24` / plasma cyan `#00eefc` glow).
- **5 Core Languages**: Full real-time i18n support across English (`EN`), French (`FR`), Chinese (`中文`), Spanish (`ES`), and German (`DE`).
- **Resilient Multi-Layer Visual Rendering**:
  - **SVG-First Base Layer (`#cyber-bee-svg-layer`)**: Embedded vector honeycomb simulation ensures zero black frames even before client-side JavaScript initialization.
  - **Dynamic 60 FPS HTML5 Canvas Overlay (`#cyber-bee-overview-canvas`)**: Smooth particle swarm dynamics illustrating idle consumer GPUs feeding 2-bit $E_8$ Gosset lattice gradients into La Ruche.
  - **Standalone Vector Visuals**: Pre-rendered `cyber-bee-poster.svg` and `exoplanet-seti-visual.svg` available for static hosting and offline inspection.
- **5 Interactive Cyber-Bee Screens**:
  1. **`01 // BEE & HIVE CONCEPT`**: Explains the Worker Bee + `La Ruche` Honeycomb Sparse MoE metaphor in simple terms with a live animated E8 Nectar flow canvas.
  2. **`02 // JOIN & COMPUTE POINTS`**: `< 1.5s` Gaming vs. Idle GPU Preemption Simulator + **Earn & Spend HiveMind Compute Points Studio** (`POST /api/v1/compute-points/redeem` for GWAYA Python coding, Astrophysics Exoplanet transit detection, Cosmic/Bee visual generation, and Lean 4 proofs).
  3. **`03 // MOE BEES (LA RUCHE)`**: Pretrained Specialist MoE Bees Catalog (`GWAYA-Code-Bee-v2.6`, `Gwen-Qwen2.5-MoE-Bee-v2.6`, `Astro-Exoplanet-SETI-Bee-v2.6`, `Lean4-Formal-Prover-Bee-v2.6`, `Gosset-E8-Math-Bee-v2.6`, `AlphaBio-Protein-Bee-v2.6`, `Rust-QUIC-Swarm-Bee-v2.6`, `Hardened-Hive-Firewall-Bee-v2.6`) hosted on **SocrateAI GCP Low-Cost Cloud Storage** (`gs://socrateai-hivemind-la-ruche-vault`).
  4. **`04 // COMMUNITY RESULTS CAROUSEL`**: 6-slide interactive milestone carousel covering Seasons 1–11.
  5. **`05 // TECH & LEADERBOARD`**: Live 60 FPS SETI Spectrum & Lattice Waterfall Analyzer, 4 Golden Engineering Invariants, and the Cyber-Bee GPU Contributor Leaderboard.

---

## 5. Verification Suite & Checksum Attestation

The automated end-to-end verification suite (`scripts/test_public_gcp_hivemind_client.py`) verifies all 12 operational subsystems over public DNS and Cloud Storage:
- **Cloud Run Deployment Revision:** `hivemind-at-home-ruche-00005-m7p` (`100%` traffic)
- **Suite SHA-256 Digest:** `723dd9a1becc13b36559d3609b62c2d8fdd072e6a36bdabefc7c3aafe1a0d797`
- **All Checks Passed:** `true` (Model download, PyTorch MoE forward pass, OpenAI completions, federated lease/submission quorum, compute points redemption, 5-language i18n dictionary, and vector media assets).


## 6. Cognitive Shield WAF, Attack Defense & Cyberpunk UI (v2.7.0)

### 6.1 Attack Defense & Zero-Trust Security Suite
The HiveMind@home gateway protects the public endpoints against web attacks, prompt injections, and Byzantine model poisoning:
1. **HTTP Security Headers Enforcement**:
   - `Content-Security-Policy`: Restricts scripts, styles, connects, media to `'self'`, `blob:`, and authorized GCP storage (`https://storage.googleapis.com`).
   - `X-Frame-Options: DENY`: Prevents clickjacking and unauthorized iframe embeddings.
   - `X-Content-Type-Options: nosniff`: Prevents MIME-confusion attacks.
   - `X-XSS-Protection: 1; mode=block`: Legacy browser reflection defense.
   - `Referrer-Policy: strict-origin-when-cross-origin`: Prevents referrer leakage.
   - `Permissions-Policy`: Restricts sensitive hardware features (camera, microphone, payment, geolocation, usb).
   - `Cross-Origin-Opener-Policy: same-origin-allow-popups`.
2. **Sliding-Window Token Bucket Rate Limiter**:
   - GET threshold: 180 requests/minute.
   - POST threshold: 45 requests/minute.
   - Returns HTTP 429 Too Many Requests with `Retry-After: 60` and `X-RateLimit-*` headers upon abuse.
   - Exposes real-time WAF telemetry at `GET /api/v1/defense/status`.
3. **Strict Input Sanitization & Payload Neutralization**:
   - `sanitize_handle`: Restricts contributor handles to `^[a-zA-Z0-9_@.\-]{2,64}$`, blocking null bytes (`\x00`), path traversal (`..`), and tag injections.
   - `sanitize_prompt_text`: Truncates inputs to 4,096 characters and neutralizes `<script>`, `javascript:`, `onerror=`, `<iframe>` into safe `[SANITIZED_INJECTION_PAYLOAD]` strings.
   - Live probe testing endpoint: `POST /api/v1/defense/test`.
4. **Byzantine Poisoning Rejection**:
   - Canonical rank $r=4$ SVD spectral energy retention check.
   - Two-statistic replay spot-check ($\text{cosine\_sim} \ge 0.95$, $\text{L2\_drift} \le 0.05$).
   - Strict monotonic holdout NLL reduction ($\text{NLL}_{\text{after}} < \text{NLL}_{\text{before}}$).
   - 100.0% poison rejection under 37.5% Byzantine adversaries.
   - 128/128 formal Lean 4 theorems (0 sorry, 0 custom axioms).

### 6.2 Cyberpunk UI & Antigravity Design Features
- **Liquid Glass Refraction**: Semi-transparent dark cards (`backdrop-filter: blur(14px)`) with subtle inner borders and layered elevation shadows.
- **Cyberpunk Chamfers**: Angled 45° chamfers on action buttons and status pills (`clip-path: polygon(...)`).
- **Tactile Feedback**: Interactive press state depressions (`:active { transform: scale(0.97) translateY(1px); }`) and hover glows.
- **Ambient HUD Scanlines**: Overlay pattern simulating high-frequency cathode display scanlines (`.cyber-scanlines`).
- **Cyber Defense Shield HUD Banner**: Persistent top-level status bar with pulsing green beacon, WAF rate-limiter counters, Byzantine rejection rates, and an interactive **Defense Audit Modal**.
- **Live Attack Defense Probe Simulator**: An in-browser simulator allowing users and auditors to trigger a live attack probe and view the cryptographic receipt.


## 7. HiveMind OpenRouter, Google Flow & Capability Tiers (v2.10.1)

### 7.1 What is HiveMind OpenRouter?
HiveMind OpenRouter is an OpenAI-compatible model gateway where:
- **Consumers** can point their favorite AI coding tools (**Continue** in VS Code/JetBrains, **OpenCode**, **Cline**, **Aider**, **Zed**) to `https://hivemind-openrouter-1003063861791.us-central1.run.app/v1` and use open coding models.
- **Producers** run local servers (Ollama, vLLM, llama.cpp) behind `scripts/hivemind_producer_shield.py` and earn HiveMind Points (HMT) for served tokens.
- **Nash Equilibrium**: Kelly proportional auction clearing for consumers with dominant-strategy producer supply, guaranteeing a win-win certificate.

### 7.2 The Google Flow (Zero-Password Easy Registration)
- **Web Sign-in**: Served at `GET /signup` on the OpenRouter with strict nonce-based CSP, rendering Google Identity Services. A 1-click Google sign-in registers the user and displays an API key (`hm-...`) once.
- **Cryptographic ID Token Verification**: `src/hivemind/router/google_auth.py` pins RS256, verifies signatures against Google's live published JWKS (`https://www.googleapis.com/oauth2/v3/certs`), validates audience, freshness, and unverified email rejection, and records single-use tokens to prevent replay attacks.
- **Privacy & Key Rotation**: Only a keyed hash of Google's opaque `sub` is stored; email addresses are never kept. Re-logging in rotates the API key (lost key recovery) while preserving account ID, role, and balance.
- **CLI Google Flow (`scripts/hivemind_connect.py`)**:
  ```bash
  # 1. Sign in via browser:
  python scripts/hivemind_connect.py register-google --browser

  # 2. Or pass a Google ID token:
  python scripts/hivemind_connect.py register-google --token <GOOGLE_ID_TOKEN>

  # 3. Or obtain one via gcloud CLI:
  python scripts/hivemind_connect.py register-google --gcloud

  # 4. Check account and available live models:
  python scripts/hivemind_connect.py check
  ```

### 7.3 Capability Tiers
| Tier ID | Model & Architecture | Minimum VRAM | Recommended Local Tag | Use Case |
| :--- | :--- | :--- | :--- | :--- |
| `hivemind/coder-lite` | Qwen2.5-Coder 3B | ~4 GB | `qwen2.5-coder:3b` | Quick edits, small functions, entry-level cards |
| `hivemind/coder` | Qwen2.5-Coder 7B | ~6 GB | `qwen2.5-coder:7b` | Everyday Python and simple game code |
| `hivemind/coder-plus` | Qwen2.5-Coder 14B | ~12 GB | `qwen2.5-coder:14b` | Large refactors, multi-file reasoning |
| `hivemind/moe-general`| gpt-oss 20B (3.6B active) | ~16 GB | `gpt-oss:20b` | General reasoning and architecture |
| `hivemind/moe-coder` | Qwen3-Coder 30B (3.3B active) | ~24 GB | `qwen3-coder:30b` | Complex agentic workflows across files |

### 7.4 Verification & Attestation
- **Google Flow Verification Suite (`scripts/test_router_google_flow.py`)**: 10/10 checks passing with SHA-256 digest `78631759c841adfa1c847af172cc47229e276a0bcf1b2fa0c75bdba926b6baad`.
- **Router Test Suite**: 227 passed, 1 skipped.
- **GWAYA Zero-Stub AST Audit**: 111/111 files passing.

### 7.5 Interactive Web Portal & GPU Compute Point Calculator (v2.10.2)
- **Root Portal & AI Playground (`GET /` and `/playground`)**:
  - In-browser chat completion console with streaming token speed (tok/s), latency (ms), and cost telemetry.
  - 1-click editor integration snippets (Python OpenAI SDK, Continue, Cline, Aider, OpenCode, cURL).
  - Live account inspector (`/v1/hivemind/me`) displaying active reservations, role, and balance.
  - Strict nonce-based CSP with `textContent`-only DOM manipulation.
- **HiveMind@home Screen 02C Calculator & Live Console**:
  - Interactive GPU selector (8 presets: RTX 3060 through RTX 4090, RX 7800 XT, Apple Silicon).
  - Idle hours slider dynamically computing monthly HMT points and unlocked free coding tokens.
  - Live OpenRouter gateway ping badge (measuring real-time latency in ms).
  - Full multi-language localization across 5 languages (`en`, `fr`, `zh`, `es`, `de`).
