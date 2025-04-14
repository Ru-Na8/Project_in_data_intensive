import os
from datetime import datetime


def pytest_configure(config):
    reports_dir = "reports"
    os.makedirs(reports_dir, exist_ok=True)

    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    report_filename = f"report_{current_time}.html"

    htmlpath = os.path.join(reports_dir, report_filename)
    config.option.htmlpath = htmlpath
