# 台股籌碼量化自動更新 PWA（方案 A：GitHub Actions + GitHub Pages）

本專案整合 **台灣證交所 OpenAPI**、**FinMind API v4** 與 **Yahoo Finance** 免費資料源，每日台灣時間 **18:00** 透過 GitHub Actions 自動執行 Purged Walk-Forward LightGBM 量化模型，並將結果輸出至靜態 PWA 網頁，支援 iPhone / Android 手機直接「加入主畫面」當成原生 App 使用。

## 專案結構

```text
tw-quant-pwa/
├── .github/workflows/
│   └── daily_update.yml        # 平日 18:00 (UTC 10:00) 自動更新排程
├── scripts/
│   └── daily_update.py         # 資料抓取、特徵工程、回測與 JSON 輸出
├── docs/                       # GitHub Pages / Cloudflare Pages 靜態網頁根目錄
│   ├── index.html              # RWD 量化決策儀表板 (支援離線與安裝)
│   ├── manifest.json           # PWA 設定檔
│   ├── sw.js                   # Service Worker (JSON 採 Network-First)
│   ├── icons/                  # 192x192 與 512x512 App 圖示
│   └── data/
│       ├── dashboard_data.json # 前端唯一讀取之最新盤後結果
│       └── portfolio_state.json# 持續追蹤目前持股與上次換股日
├── requirements.txt
└── README.md
```

## 五分鐘上線部署步驟（零成本）

1. **建立 GitHub Repository**：將本專案所有檔案上傳至新的 GitHub Repo（可設為 Public 或 Private；若使用免費方案部署 GitHub Pages 建議設為 Public，或改用 Cloudflare Pages 連結 Private Repo）。
2. **設定 FinMind Token（選配但建議）**：
   - 至 [FinMind 官網](https://finmindtrade.com/) 免費註冊取得 API Token（可將每小時上限從 300 次提升至 600 次）。
   - 於 GitHub Repo 進入 **Settings → Secrets and variables → Actions → New repository secret**，新增名稱 `FINMIND_TOKEN` 並貼上 Token。
3. **啟用 GitHub Pages**：
   - 進入 Repo 的 **Settings → Pages**。
   - **Source** 選擇 `Deploy from a branch`，**Branch** 選擇 `main`，資料夾選擇 `/docs`，點擊 **Save**。
4. **執行第一次真實資料更新**：
   - 進入 Repo 上方的 **Actions** 頁籤 → 點選左側 **TW Quant Daily Update** → 點擊右側 **Run workflow**。
   - 約 1～2 分鐘後即會自動寫入最新台股真實盤後資料並推送至 `docs/data/dashboard_data.json`。
5. **手機安裝成 App**：
   - 使用手機瀏覽器開啟您的 GitHub Pages 網址（`https://<帳號>.github.io/<Repo名稱>/`）。
   - **iPhone (Safari)**：點擊下方「分享」→「加入主畫面」。
   - **Android (Chrome)**：點擊網頁右上角「安裝 App」按鈕或瀏覽器選單「安裝應用程式」。

## 本機快速預覽測試

```bash
pip install -r requirements.txt

# 離線 Demo 測試（免聯網）
python scripts/daily_update.py --demo

# 啟動本機網頁伺服器預覽 (瀏覽器開啟 http://localhost:8000)
python -m http.server 8000 --directory docs
```
