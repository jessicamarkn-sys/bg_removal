import io
from dataclasses import dataclass

import httpx
import numpy as np
from PIL import Image, ImageDraw


BASE_URL = "http://localhost:8000"
TIMEOUT_PROCESSING_SEC = 120.0
TIMEOUT_HEALTH_SEC = 10.0


@dataclass
class TestResult:
    name: str
    passed: bool
    details: str = ""


def _make_test_image_jpeg_bytes() -> bytes:
    img = Image.new("RGB", (300, 200), (100, 150, 200))
    draw = ImageDraw.Draw(img)
    draw.ellipse([50, 25, 250, 175], fill=(255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _data_uri_prefix() -> str:
    # We don't enforce exact png/webp here, just validate it looks like a data URI.
    return "data:image"


def _try_connect(client: httpx.Client) -> bool:
    try:
        r = client.get(f"{BASE_URL}/api/health", timeout=TIMEOUT_HEALTH_SEC)
        return r.status_code == 200
    except Exception:
        return False


def run_tests() -> list[TestResult]:
    print("Testing AI Background Remover API...")
    print(f"Server: {BASE_URL}")

    test_results: list[TestResult] = []
    total_tests = 5

    timeout = httpx.Timeout(TIMEOUT_PROCESSING_SEC)
    with httpx.Client(timeout=timeout) as client:
        if not _try_connect(client):
            print("Server not running? Unable to connect.")
            return [
                TestResult("connection", False, "Unable to connect to server")
            ]

        # Test 1: Health Check
        try:
            resp = client.get(f"{BASE_URL}/api/health", timeout=TIMEOUT_HEALTH_SEC)
            j = resp.json()
            ok = j.get("status") == "healthy" and j.get("model_loaded") is True
            test_results.append(
                TestResult(
                    "Health check",
                    ok,
                    "" if ok else f"Unexpected health payload: {j}",
                )
            )
            if ok:
                print("✅ Test 1: Health check passed")
            else:
                print("❌ Test 1: Health check failed")
        except Exception as e:
            test_results.append(TestResult("Health check", False, str(e)))
            print("❌ Test 1: Health check failed")

        # Prepare test image bytes once.
        image_bytes = _make_test_image_jpeg_bytes()
        files = {"file": ("test.jpg", image_bytes, "image/jpeg")}

        # Test 2: Remove Background (quality=fast)
        try:
            resp = client.post(
                f"{BASE_URL}/api/remove-background",
                files=files,
                data={"quality": "fast", "return_metadata": "true"},
            )
            j = resp.json()
            metadata = j.get("metadata")
            ok = (
                resp.status_code == 200
                and isinstance(j.get("image"), str)
                and j["image"].startswith(_data_uri_prefix())
                and metadata is not None
                and metadata.get("total_time", 0) > 0
            )
            details = f"status={resp.status_code}, total_time={metadata.get('total_time') if metadata else None}"
            test_results.append(TestResult("Remove background (fast)", ok, details))
            if ok:
                print(f"✅ Test 2: Remove background passed ({metadata['total_time']:.2f}s)")
            else:
                print("❌ Test 2: Remove background failed")
        except Exception as e:
            test_results.append(TestResult("Remove background (fast)", False, str(e)))
            print("❌ Test 2: Remove background failed")

        # Test 3: Remove Background with different qualities (fast vs balanced)
        try:
            resp_fast = client.post(
                f"{BASE_URL}/api/remove-background",
                files=files,
                data={"quality": "fast", "return_metadata": "true"},
            )
            fast_meta = resp_fast.json().get("metadata") or {}
            fast_time = float(fast_meta.get("total_time", 0.0))

            resp_balanced = client.post(
                f"{BASE_URL}/api/remove-background",
                files=files,
                data={"quality": "balanced", "return_metadata": "true"},
            )
            balanced_meta = resp_balanced.json().get("metadata") or {}
            balanced_time = float(balanced_meta.get("total_time", 0.0))

            ok = (
                resp_balanced.status_code == 200
                and balanced_time > fast_time
                and balanced_meta.get("total_time", 0) > 0
            )
            details = f"fast_time={fast_time:.2f}s, balanced_time={balanced_time:.2f}s"
            test_results.append(TestResult("Quality comparison", ok, details))
            if ok:
                print("✅ Test 3: Quality comparison passed")
            else:
                print("❌ Test 3: Quality comparison failed")
        except Exception as e:
            test_results.append(TestResult("Quality comparison", False, str(e)))
            print("❌ Test 3: Quality comparison failed")

        # Test 4: Invalid file upload
        try:
            bad_bytes = b"this is not an image"
            bad_files = {"file": ("not_image.txt", bad_bytes, "text/plain")}
            resp = client.post(
                f"{BASE_URL}/api/remove-background",
                files=bad_files,
                data={"quality": "fast", "return_metadata": "true"},
            )
            ok = resp.status_code == 400
            test_results.append(TestResult("Invalid upload rejection", ok, str(resp.text)))
            if ok:
                print("✅ Test 4: Invalid file rejection passed")
            else:
                print("❌ Test 4: Invalid file rejection failed")
        except Exception as e:
            test_results.append(TestResult("Invalid upload rejection", False, str(e)))
            print("❌ Test 4: Invalid file rejection failed")

        # Test 5: Replace Background
        try:
            resp = client.post(
                f"{BASE_URL}/api/replace-background",
                files=files,
                data={"bg_color": "#FF0000", "quality": "fast", "return_metadata": "true"},
            )
            j = resp.json()
            ok = (
                resp.status_code == 200
                and isinstance(j.get("image"), str)
                and j["image"].startswith(_data_uri_prefix())
            )
            test_results.append(TestResult("Replace background", ok, str(resp.text)))
            if ok:
                print("✅ Test 5: Replace background passed")
            else:
                print("❌ Test 5: Replace background failed")
        except Exception as e:
            test_results.append(TestResult("Replace background", False, str(e)))
            print("❌ Test 5: Replace background failed")

    passed = sum(1 for tr in test_results if tr.passed)
    print(f"Results: {passed}/{total_tests} tests passed ✅" if passed == total_tests else f"Results: {passed}/{total_tests} tests passed ❌")
    return test_results


if __name__ == "__main__":
    results = run_tests()
    passed = sum(1 for r in results if r.passed)
    total = 5
    print(f"{passed}/{total} tests passed")
