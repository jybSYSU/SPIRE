def pytest_addoption(parser):
    parser.addoption("--download-minx", action="store_true", default=False,
                     help="download and validate two original MINX case text files")
    parser.addoption("--probe-minx-proxies", action="store_true", default=False,
                     help="probe download proxy ports and temporary isolated nodes")
    parser.addoption("--start-minx-download", action="store_true", default=False,
                     help="start the full MINX download through an independent proxy")
    parser.addoption("--recover-minx-download", action="store_true", default=False,
                     help="restart only the agent-owned download group with recovery enabled")
    parser.addoption("--retry-minx-files", action="store_true", default=False,
                     help="retry and consolidate the final failed MINX text files")
