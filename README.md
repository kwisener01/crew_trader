# XSP Alpha Council

Institutional-grade options Greeks dashboard with AI-powered analysis.

## Features

- **Real-time Market Data**: Live quotes via Tradier API
- **Advanced Greeks**: Delta, Gamma, Theta, Vega, plus second-order Greeks (Vanna, Charm, Vomma, Speed)
- **Options Chain Explorer**: Browse full options chains with Greeks
- **AI Analysis**: GPT-4 powered trading insights
- **Mobile Optimized**: Trade on the go

## Local Development Setup

### 1. Install Dependencies

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows Git Bash)
source venv/Scripts/activate

# Activate (Windows CMD)
venv\Scripts\activate

# Install packages
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your API keys:

```bash
cp .env.example .env
```

Edit `.env`:
```
TRADIER_ACCESS_TOKEN=your_tradier_token
OPENAI_API_KEY=sk-proj-your_openai_key
```

### 3. Run Locally

```bash
streamlit run app.py
```

Access at: http://localhost:8501

## Railway Deployment

### 1. Push to GitHub

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/yourusername/xsp-council.git
git push -u origin main
```

### 2. Deploy on Railway

1. Log in to [Railway.app](https://railway.app)
2. Click "New Project" → "Deploy from GitHub repo"
3. Select your `xsp-council` repository
4. **Before deploying**, configure:

**Environment Variables** (in Variables tab):
```
TRADIER_ACCESS_TOKEN=your_tradier_token
OPENAI_API_KEY=sk-proj-your_openai_key
```

**Start Command** (in Settings → Deploy):
```
streamlit run app.py --server.port=$PORT --server.address=0.0.0.0
```

5. Click "Deploy"

Your app will be live at: `https://xsp-council-production.up.railway.app`

## API Keys

### Tradier API
1. Sign up at [Tradier Developer](https://developer.tradier.com/)
2. Create a new application
3. Copy your access token

### OpenAI API
1. Sign up at [OpenAI Platform](https://platform.openai.com/)
2. Go to API Keys section
3. Create a new secret key

## Usage

1. **Live Greeks Tab**: Enter symbol, strike, DTE, and IV to calculate Greeks
2. **Options Chain Tab**: Browse full options chains with real-time Greeks
3. **AI Council Tab**: Get AI-powered analysis of your position

## Cost

- **Railway**: $5/month after free trial ($5 credit included)
- **Tradier API**: Free tier available
- **OpenAI API**: Pay per use (~$0.01-0.03 per analysis)

## Security

- Never commit `.env` file
- Use environment variables for all secrets
- Keep API keys secure and rotate regularly

## Support

For issues or questions, refer to:
- [Streamlit Docs](https://docs.streamlit.io/)
- [Tradier API Docs](https://documentation.tradier.com/)
- [OpenAI API Docs](https://platform.openai.com/docs/)
