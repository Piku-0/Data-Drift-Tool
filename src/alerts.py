# -------------------------------
# Slack and Email Alerts for Drift Detection
# -------------------------------

import smtplib
from email.mime.text import MIMEText
import requests
from config import SEND_EMAIL_ALERTS, EMAIL_RECIPIENTS, SEND_SLACK_ALERTS, SLACK_WEBHOOK_URL

def send_email_alert(subject, body):
    if not SEND_EMAIL_ALERTS:
        return
    sender_email = "rathpiyush021@gmail.com"
    sender_password = "Hiccstrid"
    msg = MIMEText(body)
    msg['Subject'] = subject
    msg['From'] = sender_email
    msg['To'] = ", ".join(EMAIL_RECIPIENTS)

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(sender_email, sender_password)
        server.sendmail(sender_email, EMAIL_RECIPIENTS, msg.as_string())

def send_slack_alert(message):
    if not SEND_SLACK_ALERTS:
        return
    payload = {"text": message}
    try:
        response = requests.post(SLACK_WEBHOOK_URL, json=payload)
        response.raise_for_status()
    except Exception as e:
        print(f"Slack alert failed: {e}")