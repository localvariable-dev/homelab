# House Price Predictor: local run and deployment

This app serves the saved scikit-learn model through a FastAPI REST API and a small browser UI. It is configured for the uploaded King County dataset and its historical sale period (May–July 2014). The model has a negative holdout R², so the estimates are for learning/demo use, not current valuations.

## Run locally

Use Python 3.14 to match the environment that generated the joblib model:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. The interactive API docs are at `http://127.0.0.1:8000/docs`.

## API endpoints

* `GET /api/health` — process and model status.
* `GET /api/model-info` — model name, training period, holdout metrics, and limitations.
* `GET /api/options` — city, ZIP code, and sale-month options learned from the model.
* `POST /api/predict` — validate a home profile and return a dollar estimate. The API applies `expm1` to the model's log-price prediction.

Example request:

```bash
curl -X POST https://estimate.example.com/api/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "bedrooms": 3,
    "bathrooms": 2,
    "sqft_living": 1930,
    "sqft_lot": 6000,
    "floors": 1,
    "waterfront": 0,
    "view": 0,
    "condition": 3,
    "sqft_above": 1930,
    "sqft_basement": 0,
    "yr_built": 1980,
    "yr_renovated": 0,
    "city": "Seattle",
    "statezip": "WA 98103",
    "sale_month": 6
  }'
```

## Deploy on Hostinger with Cloudflare

Python applications require a Hostinger VPS; Hostinger's current help page lists Python support on VPS plans, rather than its Web or Cloud hosting plans. This repository includes a Docker image and Compose setup with Caddy as the HTTPS reverse proxy. [Hostinger framework support](https://www.hostinger.com/support/which-programming-languages-and-frameworks-are-supported-at-hostinger/), [Hostinger Docker VPS template](https://www.hostinger.com/support/8306612-how-to-use-the-docker-vps-template-at-hostinger/).

### 1. Prepare the VPS and code

1. In Hostinger, create or select a Linux VPS. The Docker VPS template is the simplest option; otherwise install Docker Engine and the Compose plugin on Ubuntu.
2. From PowerShell in this project folder, replace `VPS_IP` with the IPv4 address shown in Hostinger and upload the deployment bundle:

   ```powershell
   ssh root@VPS_IP "mkdir -p /opt/house-prediction"
   scp .\release\house-price-app.zip root@VPS_IP:/opt/house-prediction/
   ```

3. Connect to the VPS, extract the bundle, and move into the app directory:

   ```bash
   ssh root@VPS_IP
   cd /opt/house-prediction
   python3 -m zipfile -e house-price-app.zip .
   ```

   The bundle includes the Docker setup, API, UI, model, and model metadata. It excludes the training archive, API token file, notebooks, and local virtual environment.
4. Confirm the model files are present:

   ```bash
   cd /opt/house-prediction
   ls -l models/house_price_model.joblib models/house_price_model_metadata.json
   ```

Hostinger's Docker Manager can deploy a Compose project, and its VPS Docker template comes with Docker and Compose installed. [Hostinger Docker Manager](https://www.hostinger.com/support/12040815-how-to-deploy-your-first-container-with-hostinger-docker-manager/).

### 2. Connect Cloudflare DNS

Use a subdomain such as `estimate.yourdomain.com` so the app does not replace a current root-domain website.

1. Add the domain to your Cloudflare account and note the two nameservers Cloudflare assigns.
2. In Hostinger's domain portfolio, open **DNS / Nameservers** and set the domain's nameservers to the Cloudflare values. The registrar remains Hostinger; Cloudflare becomes the DNS provider. Before switching, copy any existing MX, SPF, DKIM, DMARC, and other subdomain records into Cloudflare so email and existing services keep resolving. [Cloudflare nameserver setup](https://developers.cloudflare.com/dns/nameservers/update-nameservers/).
3. In Cloudflare **DNS**, add an `A` record named `estimate` pointing to the VPS IPv4 address. Turn on the orange-cloud proxy. Do not publish the app's port 8000; only Caddy's ports 80 and 443 are published.

### 3. Create the origin certificate

1. In Cloudflare, open **SSL/TLS → Origin Server → Create Certificate**. Include `estimate.yourdomain.com` as a hostname and choose PEM format.
2. On the VPS, create the certificate directory and paste the certificate/private-key contents into separate files. Cloudflare shows the private key only once; keep it private and do not commit it.
3. Set permissions and the hostname:

   ```bash
   mkdir -p certs
   nano certs/cloudflare-origin.pem
   nano certs/cloudflare-origin-key.pem
   chmod 600 certs/cloudflare-origin.pem certs/cloudflare-origin-key.pem
   cp .env.example .env
   nano .env
   ```

   Set `DOMAIN=estimate.yourdomain.com` in `.env`.

Cloudflare Origin CA is intended for traffic between Cloudflare and the origin. Use **Full (strict)** after the certificate is installed, and keep the DNS record proxied; direct browser access to the origin certificate is not trusted by public browsers. [Cloudflare Origin CA](https://developers.cloudflare.com/ssl/origin-configuration/origin-ca/), [Full (strict)](https://developers.cloudflare.com/ssl/origin-configuration/ssl-modes/full-strict/).

### 4. Start the app

Allow inbound TCP ports 80 and 443 in the Hostinger VPS firewall (and SSH on port 22 for administration). Then run:

```bash
docker compose up -d --build
docker compose ps
docker compose logs -f api proxy
```

In Cloudflare **SSL/TLS → Overview**, select **Full (strict)**. Once DNS is active, check:

* `https://estimate.yourdomain.com/` — browser app.
* `https://estimate.yourdomain.com/api/health` — health response.
* `https://estimate.yourdomain.com/docs` — REST API documentation.

### 5. Update the deployment

After updating code or the model, upload a fresh `release/house-price-app.zip` to the VPS and extract it over the existing directory, then run:

```bash
cd /opt/house-prediction
python3 -m zipfile -e house-price-app.zip .
docker compose up -d --build
```

Keep the model artifact and its training metadata together. The model was serialized with scikit-learn 1.10.0; `requirements-app.txt` pins the compatible numeric and scikit-learn versions used by the Docker image.
