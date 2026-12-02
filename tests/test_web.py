"""Exercise the real web queue using a temporary synthetic CLI contract fixture."""

import base64
import gzip
import http.client
import json
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from web.server import App, Handler, ThreadingHTTPServer


def synthetic_nifti(value):
    """2 x 2 x 2 NIfTI-1, voxel data in native little-endian uint8."""
    raw = bytearray(360)
    struct.pack_into("<i", raw, 0, 348)
    struct.pack_into("<8h", raw, 40, 3, 2, 2, 2, 1, 1, 1, 1)
    struct.pack_into("<hh", raw, 70, 2, 8)
    struct.pack_into("<8f", raw, 76, 1, 1, 1, 1, 1, 1, 1, 1)
    struct.pack_into("<f", raw, 108, 352)
    raw[344:348] = b"n+1\0"
    raw[352 + value] = 1
    return gzip.compress(raw)


class WebTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        script = root / "fixture.py"
        script.write_text(
            "import csv, json, sys\n"
            "from pathlib import Path\n"
            "def option(key): return sys.argv[sys.argv.index(key)+1]\n"
            "case = Path(option('--case'))\n"
            "assert case.name == 'SYNTHETIC'\n"
            "assert all((case / n).is_file() for n in ['ct.nii.gz', 'left_roi.nii.gz', 'right_roi.nii.gz', 'clinical.csv'])\n"
            "with (case/'clinical.csv').open() as f: assert float(next(csv.DictReader(f))['potassium']) == 4.0\n"
            "folder = Path(option('--output-dir')) / case.name\n"
            "folder.mkdir()\n"
            "if not (Path(__file__).parent/'allow-success').exists(): sys.exit(3)\n"
            "data = dict(patient_id=case.name, score_UPA=.58, fixed_threshold=.37280027433815255, threshold_class='UPA',\n"
            "            branches=dict(clinical=.5,radiomics=.2,deep_learning=1))\n"
            "(folder/'PA_MSP_result.json').write_text(json.dumps(data))\n",
            encoding="utf-8",
        )
        self.fixture_dir = root
        cfg = SimpleNamespace(data_dir=root / "storage", password="temporary-test-password",
                              predict_script=script, habitat_python=Path(sys.executable),
                              dl_python=Path(sys.executable), device="cpu", dl_visuals="none",
                              no_shap=True, left_reference=root / "left.json", right_reference=root / "right.json",
                              roi_params=root / "regions.yaml", voxel_params=root / "voxels.yaml")
        self.app = App(cfg)
        self.addCleanup(self.app.lease.close)
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        httpd.app = self.app
        self.port = httpd.server_port
        self.addCleanup(httpd.server_close)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.shutdown)
        worker = threading.Thread(target=self.app.worker)
        worker.start()
        def stop_worker():
            with self.app.ready:
                self.app.ending = True
                self.app.ready.notify_all()
            worker.join(5)
        self.addCleanup(stop_worker)
        self.auth = "Basic " + base64.b64encode(("pa:" + cfg.password).encode()).decode()

    def request(self, method, route, data=None, filename=None):
        headers = {"Authorization": self.auth}
        if filename:
            headers["X-File-Name"] = filename
        if isinstance(data, dict):
            data = json.dumps(data).encode()
            headers["Content-Type"] = "application/json"
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request(method, route, body=data, headers=headers)
            response = conn.getresponse()
            payload = response.read()
            self.assertLess(response.status, 300, payload)
            return json.loads(payload)
        finally:
            conn.close()

    def wait_for_end(self, route):
        for _ in range(100):
            item = self.request("GET", route)["case"]
            if item["status"] in {"failed", "completed"}:
                return item
            time.sleep(0.05)
        self.fail("Synthetic task did not complete")

    def test_upload_failure_retry_and_download(self):
        item = self.request("POST", "/api/cases", {"case_code": "SYNTHETIC"})["case"]
        route = "/api/cases/" + str(item["id"])
        for index, slot in enumerate(("ct", "left_roi", "right_roi")):
            self.request("PUT", route + "/files/" + slot, synthetic_nifti(index), slot + ".nii.gz")
        self.request("POST", route + "/clinical-form",
                     {"uric_acid": 300, "albumin_globulin_ratio": 1.4, "potassium": 4, "phosphorus": 1})
        self.request("POST", route + "/predict")
        failed = self.wait_for_end(route)
        self.assertEqual(failed["status"], "failed")
        self.assertIsNone(failed["result"])
        self.assertEqual(failed["artifacts"], [])
        (self.fixture_dir / "allow-success").touch()
        self.request("POST", route + "/predict")
        completed = self.wait_for_end(route)
        self.assertEqual(completed["status"], "completed")
        self.assertEqual(completed["result"]["score_UPA"], .58)
        result = self.request("GET", route + "/artifacts/PA_MSP_result.json?download=1")
        self.assertEqual(result["patient_id"], "SYNTHETIC")
        self.request("DELETE", route)
        self.assertEqual(self.request("GET", "/api/status")["stats"]["total"], 0)


if __name__ == "__main__":
    unittest.main()
