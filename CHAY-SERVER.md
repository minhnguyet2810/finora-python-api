# Chạy Python API (port 8000)

## Khi đang ở trong thư mục `python-api` (prompt: `python-api %`)

**Bước 1 – Giải phóng port 8000 (chỉ cần chạy 1 lần):**
```bash
PID=$(lsof -nP -iTCP:8000 -sTCP:LISTEN 2>/dev/null | awk 'NR>1 {print $2}' | head -1); [ -n "$PID" ] && kill -9 "$PID"
```

**Bước 2 – Chạy server (không gõ `cd python-api` vì đã ở trong python-api):**
```bash
uvicorn main:app --reload --port 8000
```

---

## Hoặc dùng script (1 lệnh, từ bất kỳ đâu)

Từ thư mục **nguyet-fin-engine**:
```bash
./python-api/start-server.sh
```

Từ thư mục **python-api**:
```bash
./start-server.sh
```

---

## Lưu ý

- **Đã ở trong `python-api`** → chỉ cần `uvicorn main:app --reload --port 8000`, không gõ `cd python-api`.
- **Lỗi "kill: not enough arguments"** → lúc đó không có tiến trình nào trên port 8000; bỏ qua và chạy luôn `uvicorn ...`.
