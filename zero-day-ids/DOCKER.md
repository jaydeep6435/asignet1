# AEGISNET — Client Installation & User Guide

Follow these steps to run **AEGISNET** on your computer or server using Docker. You do **not** need to install Python, Node.js, or any machine learning libraries manually.

---

## 1. Install Docker

- **Windows:** Install **Docker Desktop for Windows** (with WSL 2 enabled). Open Docker Desktop and wait until it says **Engine running** in the bottom-left corner.
- **Linux:** Install **Docker Engine** and the **Docker Compose** plugin (`docker compose version`).

---

## 2. Extract the AEGISNET ZIP

1. Right-click `AEGISNET_Client_Release.zip` and extract it to a folder on your computer (for example `C:\AEGISNET` on Windows or `~/aegisnet` on Linux).
2. Open that extracted folder so you can see `docker-compose.yml` inside it.

---

## 3. Open a Terminal in the Extracted Folder

- **Windows:** Click the address bar in File Explorer, type `powershell`, and press **Enter**.
- **Linux:** Open your terminal and `cd` into the extracted folder.

*(Optional)* If you want to change the web port (default `8080`) or configure operator credentials, copy `.env.docker.example` to `.env` and edit it before starting.

---

## 4. Build and Start AEGISNET

Run these two commands in order:

```bash
docker compose build
docker compose up -d
```

- The first build downloads required components and may take several minutes.
- Wait about 30 seconds for AEGISNET to finish starting and load its detection model.
- You can check that both services show `healthy` with:

```bash
docker compose ps
```

---

## 5. Open AEGISNET in Your Browser

Open your web browser and go to:

**http://localhost:8080**

---

## 6. Stop AEGISNET

When you want to stop the application, run:

```bash
docker compose down
```

> **IMPORTANT:** Never use `docker compose down -v` for normal shutdown. Adding `-v` removes named volumes and can delete stored data. Always use `docker compose down`.

---

## 7. Start AEGISNET Again

To start AEGISNET again later (without rebuilding):

```bash
docker compose up -d
```

All your uploaded datasets, detection runs, alerts, and explanations are automatically preserved.

---

## 8. View Application Logs

To watch live logs from AEGISNET:

```bash
docker compose logs -f
```

Press `Ctrl + C` to stop viewing logs (this does not stop the application).

---

## 9. Back Up Your Database and Data

Your persistent data is stored in these folders inside the extracted AEGISNET directory:
- `db/` — SQLite database (`zero_day_ids.db`) containing datasets, runs, alerts, and audit history
- `data/` — Uploaded traffic files, processed data, graphs, and SHAP explanations
- `models/` — Model checkpoints and versions
- `experiments/` — Baseline model configuration and calibration files
- `backups/` — System backup archives

To create a safe backup:
1. Stop AEGISNET:
   ```bash
   docker compose down
   ```
2. Copy the `db`, `data`, `models`, `experiments`, and `backups` folders to a safe backup location (or compress them into a `.zip` file).
3. Start AEGISNET again:
   ```bash
   docker compose up -d
   ```

---

## 10. Troubleshooting Common Docker Errors

- **`open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified`** (Windows)  
  Docker Desktop is not running. Open **Docker Desktop** from the Start menu and wait until it says **Engine running**, then run `docker compose up -d` again.
- **`port is already allocated` (port 8080)**  
  Another program is using port `8080`. Create a `.env` file from `.env.docker.example`, set `FRONTEND_PORT=8081` (or another free port), and run `docker compose up -d`.
- **Page shows loading or `502 Bad Gateway` right after startup**  
  The backend model takes ~15–30 seconds to load on first start. Wait 30 seconds and refresh `http://localhost:8080`.
- **Check container status and errors**  
  Run `docker compose ps` and `docker compose logs --tail 100` to see any startup messages.
