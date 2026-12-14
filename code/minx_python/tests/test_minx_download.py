"""Download checks, including an explicit opt-in live MINX connectivity test."""
import importlib.util
import json
from pathlib import Path
import subprocess
import pytest

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "download_minx_outputs", ROOT/"scripts/download_minx_outputs.py")
downloader = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(downloader)
URL = ("https://asdc.larc.nasa.gov/documents/misr/plume/"
       "Global-2017_Jul/093285/Plumes_O093285-B040-SPWB01.txt")
ENTRY = {"name": "O093285-B040-SPWB01", "url": URL,
         "date": "2017-07-02T04:43:41Z", "merlin_id": 149997}
EXPORT = (
    "MINX test fixture; no real heights\n"
    "POLYGON: 0\nDIRECTION: 0\nRESULTS: 2\n"
    "Point Longitude Latitude Block Cross Along Height\n"
    "1 102.958 62.689 40 255 51 1000\n"
    "2 102.960 62.690 40 256 52 1100\n"
).encode()


def test_inventory_selection_deduplicates_urls_and_filters_date():
    record = {"p_name": ENTRY["name"], "p_url": URL, "p_date": ENTRY["date"], "id": 149997}
    selected, rejected = downloader.select_entries(
        [record, record, {**record, "p_url": URL.replace("Plumes_", "../Plumes_")}],
        year=2017, month=7, names=[ENTRY["name"]])
    assert len(selected) == 1 and rejected == 1
    assert downloader.select_entries([record], year=2018)[0] == []


@pytest.mark.parametrize("url", [
    URL.replace("https:", "http:"),
    URL.replace("asdc.larc.nasa.gov", "example.org"),
    URL.replace("/093285/", "/../"),
    URL+"?token=invalid",
])
def test_rejects_unexpected_download_urls(url):
    with pytest.raises(ValueError):
        downloader.relative_path(url)


def test_rejects_html_and_truncated_minx_exports():
    assert downloader.validate_text(EXPORT)["result_rows"] == 2
    for data in [b"<html>login</html>", EXPORT.replace(b"RESULTS: 2", b"RESULTS: 3"),
                 EXPORT.replace(b"RESULTS: 2", b"RESULTS: 0"), b"error"]:
        with pytest.raises(ValueError):
            downloader.validate_text(data)


def test_download_resume_and_failed_response_do_not_create_final_file(tmp_path, monkeypatch):
    calls = []

    def success(command, **kwargs):
        calls.append(command)
        Path(command[command.index("--output")+1]).write_bytes(EXPORT)
        return subprocess.CompletedProcess(command, 0, stdout="200", stderr="")

    monkeypatch.setattr(downloader.subprocess, "run", success)
    downloaded = downloader.fetch_entry(ENTRY, tmp_path)
    assert downloaded["status"] == "downloaded" and downloaded["result_rows"] == 2
    assert downloader.fetch_entry(ENTRY, tmp_path)["status"] == "already_present"
    assert len(calls) == 1
    different = {**ENTRY, "url": URL.replace("SPWB01", "SPWR01")}
    monkeypatch.setattr(downloader.subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(
                            cmd, 28, stdout="000", stderr="SSL connection timeout"))
    failed = downloader.fetch_entry(different, tmp_path, attempts=1)
    assert failed["status"] == "failed"
    assert failed["attempts"][0]["curl_exit_code"] == 28
    assert not Path(failed["path"]).exists()


def test_exports_real_local_inventory_plans():
    inventory = ROOT/"data/labels/merlin_summary_all.json"
    if not inventory.exists():
        pytest.skip("local MERLIN inventory is unavailable")
    all_dir = ROOT/"data/minx_original/plans/all"
    july_dir = ROOT/"data/minx_original/plans/2017_07"
    assert downloader.main(["--out", str(all_dir)]) == 0
    assert downloader.main(["--out", str(july_dir), "--year", "2017", "--month", "7"]) == 0
    plan = json.loads((all_dir/"download_plan.json").read_text())
    assert plan["n_files"] > 1000
    urls = (all_dir/"download_urls.txt").read_text().splitlines()
    assert len(urls) == len(set(urls)) == plan["n_files"]
    assert URL in urls
    assert all(entry["date"].startswith("2017-07-")
               for entry in json.loads((july_dir/"download_plan.json").read_text())["files"])


def test_live_original_minx_download(request):
    if not request.config.getoption("--download-minx"):
        pytest.skip("use --download-minx for the live original MINX download")
    out = ROOT/"data/minx_original/case_20170702"
    code = downloader.main([
        "--out", str(out), "--year", "2017", "--month", "7",
        "--name", ENTRY["name"], "--name", "O093285-B040-SPWR01",
        "--download", "--workers", "2", "--attempts", "1", "--timeout", "15",
    ])
    report = json.loads((out/"download_report.json").read_text())
    assert report["n_requested"] == 2
    assert code == 0, (
        "Original MINX download failed; see "+str(out/"download_report.json"))


def test_imported_original_minx_case_contents():
    source = ROOT/"data/validation_case_20170702/Plumes_O093285-B040-SPWB01.txt"
    if not source.exists():
        pytest.skip("original MINX case file unavailable")
    assert downloader.validate_text(source.read_bytes())["result_rows"] == 144
    assert "MINX version   : V4.0" in source.read_text()


def test_live_minx_proxy_routes(request):
    if not request.config.getoption("--probe-minx-proxies"):
        pytest.skip("use --probe-minx-proxies to test local proxy routes")
    spec = importlib.util.spec_from_file_location(
        "minx_proxy_probe", ROOT/"scripts/probe_minx_proxy.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    report = probe.main(["--probe-nodes", "--node-limit", "12"])
    assert report["n_routes_tested"] >= 6
    assert not report["existing_proxy_services_modified"]
    assert report["n_success"] > 0, "No tested route could reach the original MINX file"


def test_local_original_exports_and_proxy_download_command(tmp_path, monkeypatch):
    source = tmp_path/"local"
    source.mkdir()
    (source/"Plumes_O093285-B040-SPWB01.txt").write_bytes(EXPORT)
    (source/"Plumes_O093285-B040-SPWR01.txt").write_bytes(b"<html>error</html>")
    out = tmp_path/"out"
    out.mkdir()
    report = downloader.import_existing(
        [ENTRY, {**ENTRY, "url": URL.replace("SPWB01", "SPWR01")}], source, out)
    assert report["n_imported_or_present"] == 1 and report["n_invalid"] == 1
    commands = []

    def success(command, **kwargs):
        commands.append(command)
        Path(command[command.index("--output")+1]).write_bytes(EXPORT)
        return subprocess.CompletedProcess(command, 0, stdout="200", stderr="")

    monkeypatch.setattr(downloader.subprocess, "run", success)
    result = downloader.fetch_entry(ENTRY, tmp_path/"network", proxy="http://127.0.0.1:10909")
    assert result["status"] == "downloaded"
    assert commands[0][commands[0].index("--proxy")+1] == "http://127.0.0.1:10909"


def test_start_full_minx_download_job(request):
    if not request.config.getoption("--start-minx-download"):
        pytest.skip("use --start-minx-download to start the full background download")
    import os
    import sys
    import time
    out = ROOT/"data/minx_original/all"
    out.mkdir(parents=True, exist_ok=True)
    status_file = out/"running_job.json"
    if status_file.exists():
        existing = json.loads(status_file.read_text())
        if existing["state"] in ("downloading", "probing_nodes", "waiting_for_working_route", "recovering_proxy"):
            try:
                os.kill(existing["pid"], 0)
                if b"run_minx_download_proxy.py" not in Path("/proc/{}/cmdline".format(existing["pid"])).read_bytes():
                    raise ProcessLookupError("stale download PID")
                if not request.config.getoption("--recover-minx-download"):
                    print("Download job is already running:", existing["pid"])
                    return
                import signal
                import shutil
                pid = existing["pid"]
                assert b"run_minx_download_proxy.py" in Path(f"/proc/{pid}/cmdline").read_bytes()
                assert os.getpgid(pid) == pid
                children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
                scratch_dirs = []
                for child in children:
                    try:
                        parts = Path(f"/proc/{child}/cmdline").read_bytes().split(bytes([0]))
                        for part in parts:
                            candidate = Path(part.decode(errors="replace"))
                            if candidate.name == "sing_box.json" and candidate.parent.name.startswith("minx_download_proxy_"):
                                scratch_dirs.append(candidate.parent)
                    except OSError:
                        pass
                os.killpg(pid, signal.SIGTERM)
                time.sleep(2)
                for scratch in scratch_dirs:
                    if scratch.parent == Path("/tmp"):
                        shutil.rmtree(scratch, ignore_errors=True)
            except ProcessLookupError:
                pass
    with (out/"download.log").open("a") as log:
        process = subprocess.Popen(
            [sys.executable, str(ROOT/"scripts/run_minx_download_proxy.py")],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True)
    deadline = time.monotonic()+60
    while time.monotonic() < deadline and process.poll() is None:
        if status_file.exists():
            status = json.loads(status_file.read_text())
            if status.get("pid") == process.pid and status["state"] in ("downloading", "probing_nodes", "waiting_for_working_route"):
                print(json.dumps(status, ensure_ascii=False))
                return
        time.sleep(0.5)
    if process.poll() is None:
        process.terminate()
    assert False, "Download startup failed; see "+str(out/"download.log")


def test_real_reference_export_and_repaired_file():
    spec = importlib.util.spec_from_file_location(
        "minx_reference", ROOT/"scripts/inspect_minx_reference.py")
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    case_dir = ROOT/"data/validation_case_20170702"
    summaries = {}
    for band in ("B", "R"):
        name = f"O093285-B040-SPW{band}01"
        source = case_dir/f"Plumes_{name}.txt"
        if not source.exists():
            pytest.skip("original MINX references unavailable")
        summary = reader.inspect_reference(
            source, ROOT/"results/validation_case_20170702/original_reference"/name)
        assert summary["metadata"]["MINX version"] == "V4.0"
        assert summary["n_polygon_vertices"] == 11
        summaries[band] = summary
    assert summaries["B"]["result_rows"] == 144
    assert summaries["B"]["stats"]["filtered_height_m"]["n_valid"] == 81
    assert summaries["B"]["stats"]["filtered_height_m"]["median_original_export_m"] == 1856
    assert summaries["B"]["stats"]["filtered_height_m"]["median_above_fire_m"] == 1563
    repaired = case_dir/"Plumes_O093407-B106-SPWR01.txt.part"
    if repaired.exists():
        assert downloader.validate_text(repaired.read_bytes())["result_rows"] == 224
        target = ROOT/"data/minx_original/all/Global-2017_Jul/093407"/repaired.stem
        target.parent.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copy2(repaired, target)
        checked = downloader.validate_text(target.read_bytes())
        downloader.write_json(case_dir/"repair_093407_report.json", {
            "source_incomplete_file": str(ROOT.parent/"download_plume/MISR_Plumes_2017_Jul"/repaired.stem),
            "repaired_path": str(target), "original_saved_rows": 62, **checked,
        })


def test_reference_availability_manifest():
    case_dir = ROOT/"data/validation_case_20170702"
    source = case_dir/"Plumes_O093285-B040-SPWB01.txt"
    if not source.exists():
        pytest.skip("original MINX reference unavailable")
    checked = downloader.validate_text(source.read_bytes())
    manifest_path = case_dir/"manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["original_reference"] = {
        "status": "available", "path": str(source), **checked,
        "minx_version": "V4.0", "source": "user download_plume plus independent proxy verification",
        "valid_filtered_heights": 81, "polygon_vertices": 11, "direction_vertices": 5,
    }
    manifest["required_not_yet_downloaded"] = [
        "Exact timing and registration corrections for matched original-reference validation"]
    manifest["validation_status"] = (
        "MISR inputs and original MINX reference tables available; precise same-point comparison pending.")
    downloader.write_json(manifest_path, manifest)
    assert manifest["original_reference"]["result_rows"] == 144


def test_batch_stops_and_records_deferred_urls_when_proxy_fails(tmp_path, monkeypatch):
    records = [
        {"p_name": f"O093285-B040-SPWB{i:02d}",
         "p_url": URL.replace("SPWB01", f"SPWB{i:02d}"),
         "p_date": ENTRY["date"], "id": i}
        for i in range(1, 6)]
    inventory = tmp_path/"inventory.json"
    inventory.write_text(json.dumps(records))
    monkeypatch.setattr(downloader.subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(
                            cmd, 28, stdout="000", stderr="SSL connection timeout"))
    out = tmp_path/"out"
    code = downloader.main([
        "--inventory", str(inventory), "--out", str(out), "--download",
        "--workers", "1", "--attempts", "1", "--stop-after-network-failures", "1"])
    report = json.loads((out/"download_report.json").read_text())
    progress = json.loads((out/"progress.json").read_text())
    assert code == 4
    assert report["aborted_due_to_network"] and report["n_deferred"] == 4
    assert report["n_failed"] == 1 and not progress["complete"]


def test_completed_local_reference_file_count():
    out = ROOT/"data/minx_original/all"
    if not out.exists():
        pytest.skip("full download directory unavailable")
    files = list(out.glob("Global-*/*/Plumes_*.txt"))
    complete = []
    for path in files:
        checked = downloader.validate_text(path.read_bytes())
        complete.append({"path": str(path), "size_bytes": checked["size_bytes"]})
    report = {"n_verified_complete": len(complete),
              "size_bytes": sum(item["size_bytes"] for item in complete),
              "note": "Snapshot of completed files; excludes partial downloads and probe files."}
    downloader.write_json(out/"verified_snapshot.json", report)
    print(json.dumps(report))
    assert len(complete) >= 1788


def test_listener_check_handles_closed_ports_and_live_listeners():
    import socket
    spec = importlib.util.spec_from_file_location(
        "minx_job", ROOT/"scripts/run_minx_download_proxy.py")
    job = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(job)
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        port = server.getsockname()[1]
        server.listen()
        assert job.port_has_listener(port)
    assert not job.port_has_listener(port)


def test_retry_final_failed_minx_files(request):
    if not request.config.getoption("--retry-minx-files"):
        pytest.skip("use --retry-minx-files for final missing-file retries")
    spec = importlib.util.spec_from_file_location(
        "retry_minx", ROOT/"scripts/retry_failed_minx_downloads.py")
    retry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(retry)
    summary = retry.main()
    assert summary["n_requested"] == 85750
    assert summary["n_failed"] == 0 and summary["n_complete"] == 85750
    assert summary["all_files_have_sha256"]
    assert sum(summary["files_by_year"].values()) == summary["n_complete"]
