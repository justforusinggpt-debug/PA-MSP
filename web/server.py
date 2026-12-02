"""Single-user, loopback-only PA-MSP web interface for the operator's own server."""

import argparse
import base64
import csv
import datetime as dt
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import secrets
import shutil
import sqlite3
import subprocess
import sys
import threading
from urllib.parse import parse_qs, quote, unquote, urlsplit
from uuid import uuid4
from zipfile import BadZipFile, ZipFile


PUBLIC = Path(__file__).resolve().parent / "public"
MODEL = PUBLIC.parent.parent / "model" / "pa_msp_deployment"
sys.path.insert(0, str(MODEL))
from fusion_score import THRESHOLD, predicted_subtype, score_modalities
FIELDS = ("uric_acid", "albumin_globulin_ratio", "potassium", "phosphorus")
EXTENSIONS = {s: (".nii.gz", ".nii") for s in ("ct", "left_roi", "right_roi")}
EXTENSIONS["clinical"] = (".csv", ".xlsx")
RESEARCH_FILES = {".csv", ".json", ".pdf", ".png", ".svg", ".html"}
ACTIVE = {"queued", "running"}


class RequestError(Exception):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def numeric_fields(row):
    try:
        values = {field: float(row[field]) for field in FIELDS}
    except (KeyError, TypeError, ValueError, OverflowError):
        raise RequestError(400, "请填写全部四个临床数值")
    if not all(math.isfinite(value) and value > 0 for value in values.values()):
        raise RequestError(400, "四项指标应为有限正数，请核对单位")
    return values


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    if len(rows) != 2 or len(rows[0]) != len(rows[1]):
        raise RequestError(400, "CSV 应含表头及一行患者数据")
    keys = [field.strip() for field in rows[0]]
    if any(keys.count(field) != 1 for field in FIELDS):
        raise RequestError(400, "CSV 缺少临床字段或存在重复字段")
    return numeric_fields(dict(zip(keys, rows[1])))


def read_workbook(path):
    try:
        from openpyxl import load_workbook
    except ImportError:
        raise RequestError(400, "读取 XLSX 需在网站环境安装 openpyxl，或使用 CSV / 在线表单")
    try:
        with ZipFile(path) as archive:
            if sum(i.file_size for i in archive.infolist()) > 32 * 1024**2:
                raise RequestError(413, "请使用仅包含单个病例的临床工作簿")
        with path.open("rb") as f:
            book = load_workbook(f, read_only=True, data_only=True, keep_links=False)
            try:
                sheet = book["Clinical"] if "Clinical" in book else book.active
                rows = []
                for row in sheet.values:
                    if any(v is not None and str(v).strip() for v in row):
                        rows.append(row)
                    if len(rows) > 2:
                        break
            finally:
                book.close()
    except (BadZipFile, KeyError, ValueError, SyntaxError):
        raise RequestError(400, "无效 XLSX 文件")
    if len(rows) != 2:
        raise RequestError(400, "XLSX 应含表头及一行患者数据")
    keys = [str(k).strip() for k in rows[0]]
    if any(keys.count(field) != 1 for field in FIELDS):
        raise RequestError(400, "XLSX 缺少临床字段或存在重复字段")
    return numeric_fields(dict(zip(keys, rows[1])))


def artifact_list(folder):
    if not folder or not folder.is_dir():
        return []
    root = folder.resolve()
    return [{"path": p.relative_to(folder).as_posix(), "size": p.stat().st_size}
            for p in sorted(folder.rglob("*")) if p.is_file() and
            p.suffix.lower() in RESEARCH_FILES and root in p.resolve().parents]


class App:
    def __init__(self, config):
        self.config = config
        self.root = config.data_dir.resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        # Only one process may own and recover this task queue, even on a different port.
        self.lease = sqlite3.connect(str(self.root / "service.lock"), timeout=0)
        self.lease.execute("BEGIN EXCLUSIVE")
        self.lock = threading.RLock()
        self.ready = threading.Condition(self.lock)
        self.auth = base64.b64encode(("pa:" + config.password).encode("utf-8"))
        self.cases = {}
        for path in self.root.glob("[0-9]*/case.json"):
            case = json.loads(path.read_text(encoding="utf-8"))
            self.cases[case["id"]] = case
            if case["status"] == "running":
                self.update(case, status="failed", error_message="上次服务中断。请核对资源后重新运行。")
        self.ending = False

    def store(self, case):
        path = self.root / str(case["id"]) / "case.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(case, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        temporary.replace(path)

    def update(self, case, **fields):
        with self.lock:
            changed = dict(case, updated_at=stamp(), **fields)
            self.store(changed)
            case.update(changed)

    def create(self, payload):
        code = str(payload.get("case_code", "")).strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", code):
            raise RequestError(400, "请使用字母、数字、点、下划线或连字符作为研究编号")
        if any(c["case_code"] == code for c in self.cases.values()):
            raise RequestError(409, "研究编号已存在")
        while True:
            ident = secrets.randbelow(2**48) + 1
            folder = self.root / str(ident)
            if not folder.exists():
                break
        (folder / "inputs" / code).mkdir(parents=True)
        case = dict(id=ident, case_code=code, note=str(payload.get("note", ""))[:500],
                    status="draft", files={}, clinical=None, result=None, published=None,
                    created_at=stamp(), updated_at=stamp(), completed_at=None, worker_id="",
                    error_message="", progress_pct=0, progress_stage="")
        self.store(case)
        self.cases[ident] = case
        return case

    def describe(self, case, detail=False):
        item = {k: v for k, v in case.items() if k != "published"}
        if detail:
            item["artifacts"] = artifact_list(self.outputs(case))
        return item

    def inputs(self, case):
        return self.root / str(case["id"]) / "inputs" / case["case_code"]

    def outputs(self, case):
        if case["published"] and case["status"] == "completed":
            return self.root / str(case["id"]) / "runs" / case["published"] / case["case_code"]

    def run_next(self):
        with self.ready:
            while not self.ending:
                case = next((c for c in self.cases.values() if c["status"] == "queued"), None)
                if case:
                    break
                self.ready.wait()
            else:
                return False
            self.update(case, status="running", worker_id="self-hosted",
                        progress_stage="正在当前服务器运行 PA-MSP", progress_pct=10)

        try:
            run_id = uuid4().hex
            run = self.root / str(case["id"]) / "runs" / run_id
            run.mkdir(parents=True)
            cfg = self.config
            command = [str(cfg.habitat_python), "-u", str(cfg.predict_script), "--case",
                       str(self.inputs(case)), "--output-dir", str(run), "--device", cfg.device,
                       "--dl-python", str(cfg.dl_python), "--dl-visuals", cfg.dl_visuals,
                       "--left-habitat-reference", str(cfg.left_reference),
                       "--right-habitat-reference", str(cfg.right_reference),
                       "--voxel-params", str(cfg.voxel_params), "--roi-params", str(cfg.roi_params)]
            if cfg.no_shap:
                command.append("--no-shap")
            with (run / "inference.log").open("wb") as log:
                proc = subprocess.run(command, cwd=cfg.predict_script.parent,
                                      stdout=log, stderr=subprocess.STDOUT, check=False)
            if proc.returncode:
                raise ValueError("推理未完成。请在本机检查运行日志 " +
                                 (run / "inference.log").relative_to(self.root).as_posix())
            result = json.loads((run / case["case_code"] / "PA_MSP_result.json").read_text(encoding="utf-8-sig"))
            from_result = ("clinical", "radiomics", "deep_learning")
            values = [result["branches"][b] for b in from_result]
            score, threshold = result["score_UPA"], result["fixed_threshold"]
            if (result["patient_id"] != case["case_code"]
                    or any(type(v) not in (float, int) or not 0 <= v <= 1 for v in [score, threshold] + values)
                    or not math.isclose(threshold, THRESHOLD, rel_tol=0, abs_tol=1e-12)
                    or result["threshold_class"] != predicted_subtype(score)
                    or not math.isclose(score, score_modalities(*values), rel_tol=0, abs_tol=1e-10)):
                raise ValueError("患者编号、概率加权分数或阈值分型校验失败")
            self.update(case, status="completed", published=run_id, result=result,
                        completed_at=stamp(), progress_stage="完成", progress_pct=100)
        except Exception as exc:
            self.update(case, status="failed", error_message=str(exc))
        return True

    def worker(self):
        while self.run_next():
            pass


class Handler(BaseHTTPRequestHandler):
    server_version = "PA-MSP"

    def setup(self):
        super().setup()
        self.connection.settimeout(60)

    def log_message(self, fmt, *args):
        pass

    def headers_for_response(self, status, mime, length):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "SAMEORIGIN")

    def reply(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        self.headers_for_response(status, "application/json; charset=utf-8", len(body))
        if status == 401:
            self.send_header("WWW-Authenticate", 'Basic realm="Self-hosted PA-MSP"')
        self.end_headers()
        self.wfile.write(body)

    def file(self, path, download=False, artifact=False):
        mime = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        with path.open("rb") as src:
            self.headers_for_response(200, mime, os.fstat(src.fileno()).st_size)
            if artifact:
                # Result files cannot contact external services or the authenticated application.
                self.send_header("Content-Security-Policy", "sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval' blob:; style-src 'unsafe-inline'; img-src data: blob:; worker-src blob:; connect-src 'none'")
            else:
                self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-src 'self'; object-src 'none'; frame-ancestors 'self'; base-uri 'none'")
            if download:
                self.send_header("Content-Disposition", "attachment; filename*=UTF-8''" + quote(path.name))
            self.end_headers()
            shutil.copyfileobj(src, self.wfile, length=256*1024)

    def length(self, ceiling):
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise RequestError(411, "缺少有效的文件长度")
        if not 0 < size <= ceiling:
            raise RequestError(413, "文件为空或超过大小限制")
        return size

    def body(self):
        data = json.loads(self.rfile.read(self.length(16*1024)).decode("utf-8"))
        if not isinstance(data, dict):
            raise RequestError(400, "JSON 应为对象")
        return data

    def upload(self, app, case, slot, via_form=False):
        if case["status"] != "draft":
            raise RequestError(409, "仅可修改草稿的输入")
        if slot not in EXTENSIONS:
            raise RequestError(400, "未知文件类别")
        name = "clinical.csv" if via_form else unquote(self.headers.get("X-File-Name", ""))
        ext = next((e for e in EXTENSIONS[slot] if name.lower().endswith(e)), None)
        if not ext:
            raise RequestError(400, "文件扩展名与输入类型不符")
        dest = app.inputs(case) / (slot + ext)
        tmp = dest.with_name(".upload-" + uuid4().hex)
        try:
            clinical = case["clinical"]
            if via_form:
                clinical = numeric_fields(self.body())
                with tmp.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=FIELDS)
                    writer.writeheader()
                    writer.writerow(clinical)
            else:
                remaining = self.length(8*1024**2 if slot == "clinical" else 1024**3)
                with tmp.open("wb") as f:
                    while remaining:
                        block = self.rfile.read(min(remaining, 256*1024))
                        if not block:
                            raise RequestError(400, "文件上传中断")
                        f.write(block)
                        remaining -= len(block)
                if slot == "clinical":
                    clinical = read_csv(tmp) if ext == ".csv" else read_workbook(tmp)
            old_name = case["files"].get(slot)
            tmp.replace(dest)
            if old_name and old_name != dest.name:
                (dest.parent / old_name).unlink(missing_ok=True)
            app.update(case, files=dict(case["files"], **{slot: dest.name}), clinical=clinical)
        finally:
            tmp.unlink(missing_ok=True)
        self.reply(200, {"ok": True})

    def handle_request(self):
        app = self.server.app
        host = self.headers.get("Host", "")
        if not re.fullmatch(r"(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?", host):
            raise RequestError(403, "请通过本地回环地址访问")
        if self.command != "GET":
            origin = self.headers.get("Origin")
            if (origin and origin != "http://" + host) or self.headers.get("Sec-Fetch-Site") == "cross-site":
                raise RequestError(403, "仅支持本网站提交请求")
        auth = self.headers.get("Authorization", "").split(" ", 1)
        if len(auth) != 2 or auth[0].lower() != "basic" or not hmac.compare_digest(auth[1].encode(), app.auth):
            raise RequestError(401, "请输入本次服务的登录信息")
        parts = urlsplit(self.path)
        path, method = parts.path, self.command
        if method == "GET" and path in ("/", "/index.html", "/app.js", "/styles.css"):
            return self.file(PUBLIC / (path.lstrip("/") or "index.html"))
        if method == "GET" and path == "/api/templates/clinical.csv":
            return self.file(MODEL / "clinical_template.csv", download=True)
        with app.ready:
            if path == "/api/status" and method == "GET":
                counts = {s: sum(c["status"] == s for c in app.cases.values())
                          for s in ("queued", "running", "completed", "failed")}
                counts["total"] = len(app.cases)
                return self.reply(200, {"stats": counts, "workers": [
                    {"mode": "real", "online": True, "gpu_info": app.config.device}]})
            if path == "/api/cases":
                if method == "GET":
                    return self.reply(200, {"cases": [app.describe(c) for c in sorted(
                        app.cases.values(), key=lambda c: c["updated_at"], reverse=True)]})
                if method == "POST":
                    return self.reply(201, {"case": app.describe(app.create(self.body()))})
            m = re.fullmatch(r"/api/cases/([0-9]+)(?:/(.*))?", path)
            if not m or int(m[1]) not in app.cases:
                raise RequestError(404, "未找到该资源")
            case, action = app.cases[int(m[1])], m[2] or ""
            if not action and method == "GET":
                return self.reply(200, {"case": app.describe(case, detail=True)})
            if action == "predict" and method == "POST":
                if case["status"] in ACTIVE:
                    raise RequestError(409, "该任务已排队或正在运行")
                if set(case["files"]) != set(EXTENSIONS):
                    raise RequestError(400, "请上传 CT、双侧 ROI 和临床输入")
                app.update(case, status="queued", result=None, completed_at=None, error_message="",
                           progress_stage="等待本机运行", progress_pct=0)
                app.ready.notify()
                return self.reply(202, {"ok": True})
            if action == "clinical-form" and method == "POST":
                return self.upload(app, case, "clinical", via_form=True)
            if action.startswith("files/") and method == "PUT":
                return self.upload(app, case, action[6:])
            if action.startswith("artifacts/") and method == "GET":
                folder = app.outputs(case)
                rel = unquote(action[10:])
                if rel not in {a["path"] for a in artifact_list(folder)}:
                    raise RequestError(404, "未找到该结果")
                return self.file(folder / rel, download=parse_qs(parts.query).get("download") == ["1"], artifact=True)
            if not action and method == "DELETE":
                if case["status"] in ACTIVE:
                    raise RequestError(409, "任务结束后才能删除")
                shutil.rmtree(app.root / str(case["id"]))
                del app.cases[case["id"]]
                return self.reply(200, {"ok": True})
        raise RequestError(404, "未知请求")

    def dispatch(self):
        try:
            self.handle_request()
        except RequestError as exc:
            self.reply(exc.status, {"error": str(exc)})
        except (json.JSONDecodeError, UnicodeError, csv.Error):
            self.reply(400, {"error": "输入格式无效"})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except OSError:
            self.reply(500, {"error": "本机文件读写失败，请检查数据目录及剩余空间"})

    do_GET = do_POST = do_PUT = do_DELETE = dispatch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path, help="Private directory outside the checkout")
    parser.add_argument("--port", default=8080, type=int)
    parser.add_argument("--habitat-python", required=True, type=Path)
    parser.add_argument("--dl-python", required=True, type=Path)
    parser.add_argument("--predict-script", type=Path, default=MODEL / "predict_case.py")
    parser.add_argument("--voxel-params", type=Path, default=MODEL / "configs/config19.yaml")
    parser.add_argument("--roi-params", type=Path, default=MODEL / "configs/exampleCT.yaml")
    parser.add_argument("--left-reference", required=True, type=Path)
    parser.add_argument("--right-reference", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dl-visuals", choices=("none", "ig", "gradcam", "both"), default="both")
    parser.add_argument("--no-shap", action="store_true")
    cfg = parser.parse_args()
    for key, val in vars(cfg).items():
        if isinstance(val, Path):
            value = val.expanduser().absolute()
            if key != "data_dir" and not value.is_file():
                parser.error(f"--{key.replace('_', '-')} is missing: {value}")
            setattr(cfg, key, value)
    if cfg.data_dir.resolve() == MODEL.parent.parent or MODEL.parent.parent in cfg.data_dir.resolve().parents:
        parser.error("Choose a private --data-dir outside the repository")
    os.umask(0o077)
    cfg.password = secrets.token_urlsafe(24)
    preflight = [str(cfg.habitat_python), str(cfg.predict_script), "--check-assets",
                 "--dl-python", str(cfg.dl_python), "--roi-params", str(cfg.roi_params),
                 "--voxel-params", str(cfg.voxel_params),
                 "--left-habitat-reference", str(cfg.left_reference),
                 "--right-habitat-reference", str(cfg.right_reference)]
    if cfg.no_shap:
        preflight.append("--no-shap")
    subprocess.run(preflight, check=True, cwd=cfg.predict_script.parent)
    app = App(cfg)
    with ThreadingHTTPServer(("127.0.0.1", cfg.port), Handler) as httpd:
        httpd.app = app
        thread = threading.Thread(target=app.worker, name="pa-msp-local-inference")
        thread.start()
        print(f"Open http://127.0.0.1:{httpd.server_port}  |  Login: pa  |  Password: {cfg.password}", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            with app.ready:
                app.ending = True
                app.ready.notify_all()
            thread.join()
            app.lease.close()


if __name__ == "__main__":
    main()
