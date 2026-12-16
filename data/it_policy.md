# Company IT & Security Policy Handbook

## VPN & Remote Access Troubleshooting
If your corporate laptop cannot connect to the company VPN (`vpn.company.internal`), follow these steps in order:

1. **Check Base Internet Connectivity**: Confirm you can reach public websites and that captive portals (hotel/airport Wi-Fi login pages) are completed before starting the VPN client.
2. **Restart the VPN Client**: Fully quit the WireGuard / OpenVPN Connect client from the system tray and relaunch it.
3. **Verify MFA Push Approval**: Check your Authenticator app for a pending MFA approval prompt; VPN connections time out after 30 seconds if MFA is not approved.
4. **Flush Local DNS Cache**:
   - Windows: run `ipconfig /flushdns` in Command Prompt.
   - macOS: run `sudo dscacheutil -flushcache; sudo killall -HUP mDNSResponder` in Terminal.
5. **Switch to Backup Gateway**: Select the secondary gateway (`vpn-ap-south.company.internal`) in the VPN profile dropdown if the primary gateway fails.
6. **Escalate Expired Certificates**: If the client shows `TLS handshake failed` or `certificate expired`, do not attempt to bypass security settings — submit an IT Support ticket with the exact error screenshot.

---

## Password Reset & Account Access Policy
For security and audit compliance, **automated chat assistants and the Helpdesk Agent cannot directly reset passwords, unlock accounts, or modify IAM permissions**.

### How to Reset Your Password
1. Navigate to the Self-Service SSO Portal at `sso.company.internal/reset` from any trusted browser.
2. Verify your identity using your registered MFA device (hardware key or Authenticator OTP).
3. Set a new passphrase of at least **14 characters** (cannot reuse the last 5 passwords).

### Locked Out or Lost MFA Device?
- If you are locked out of SSO or lost your MFA device, raise an **IT Support Ticket** using the Helpdesk `create_ticket` tool (category: `ACCESS`) or contact the IT Service Desk during business hours for live video identity verification.

---

## Hardware & Equipment Support Policy
Employees experiencing hardware defects (broken monitors, malfunctioning keyboards, battery swelling, docking station failures, or laptop damage) must report the issue through an IT ticket.

### Reporting a Hardware Issue
1. Provide a clear summary of the defect (e.g., cracked screen, monitor flickering, no power).
2. Include your **asset tag** (if readable), **office location / desk number**, or **shipping address** for remote replacements.
3. Use the Helpdesk `create_ticket` tool (category: `HARDWARE`) to log the request. Standard replacement turnaround is **2 business days** for office staff and **3–5 business days** via courier for remote employees.
