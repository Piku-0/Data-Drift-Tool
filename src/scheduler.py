# -------------------------------
# Scheduler Script for Automated Drift Checks
# -------------------------------

import schedule
import time
from drift_checker import run_drift_check

def job():
    print("Running daily drift check...")
    run_drift_check()  # Alerts will be triggered automatically
    print("Drift check complete!")

schedule.every().day.at("01:00").do(job)  # Daily at 1 AM

while True:
    schedule.run_pending()
    time.sleep(60)

