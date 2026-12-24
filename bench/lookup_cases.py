"""Original fixtures for simple local file lookup."""

CASES = [
    dict(
        name="backup-window",
        files={
            "operations.md": """# Backup schedule
Nightly snapshot: 02:30 UTC
Weekly integrity review: Friday
Backup retention: 28 days
"""
        },
        prompt="Check operations.md and tell me the day of the weekly integrity review. Just the day.",
        answer="Friday",
    ),
    dict(
        name="release-channel",
        files={
            "release.toml": """[release]
channel = "canary"
owner = "release team"
rollback = true
"""
        },
        prompt="What's the release channel in release.toml? Give only its name.",
        answer="canary",
    ),
    dict(
        name="meeting-room",
        files={
            "agenda.txt": """Workshop: accessibility
Date: Thursday
Room: Maple
Duration: 45 minutes
"""
        },
        prompt="Which room is booked for the workshop in agenda.txt? Just the room name.",
        answer="Maple",
    ),
    dict(
        name="shipping-method",
        files={
            "dispatch.md": """# Dispatch notes
Domestic shipment defaults are recorded in shipping.ini.
International orders require manual review.
""",
            "shipping.ini": """[domestic]
service = express
package = carton
insurance = included
""",
        },
        prompt="Starting from dispatch.md, find the default domestic shipping service. Give just the service name.",
        answer="express",
    ),
    dict(
        name="export-format",
        files={
            "report.md": """# Weekly report
Use the settings in export.json for distribution.
The report is produced on Monday.
""",
            "export.json": """{
  "format": "parquet",
  "compression": "snappy",
  "includeHeaders": true
}
""",
        },
        prompt="According to the export settings referenced by report.md, what file format is used? Just the format name.",
        answer="parquet",
    ),
    dict(
        name="onboarding-location",
        files={
            "welcome.md": """# Staff welcome
The first-day arrangements are in arrival.txt.
Lunch will be provided.
""",
            "arrival.txt": """Start time: 09:15
Reception: West entrance
Host: Office manager
""",
        },
        prompt="Find the first-day reception location referenced by welcome.md. Give only the location.",
        answer="West entrance",
    ),
]
