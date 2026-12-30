
from pathlib import Path
import pandas as pd
import streamlit as st
import uuid
from datetime import datetime

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]
ALERT_FILE = BASE_DIR / "data" / "alerts.csv"
AUDIT_FILE = BASE_DIR / "data" / "alert_audit_log.csv"

st.set_page_config(
    page_title="Alert Management | AlertIQ",
    page_icon="🚨",
    layout="wide"
)

st.title("🚨 Alert Management")
st.caption("AML alert investigation and governance workflow")

if not ALERT_FILE.exists():
    st.error("alerts.csv not found. Initialize Alert Management from the notebook first.")
    st.stop()

alerts = pd.read_csv(ALERT_FILE)

if alerts.empty:
    st.info("No alerts available.")
    st.stop()

# Ensure workflow columns exist
defaults = {
    "status": "New",
    "investigator": "Unassigned",
    "investigation_notes": "",
    "decision": "Pending"
}

for col, default in defaults.items():
    if col not in alerts.columns:
        alerts[col] = default

# KPI section
total = len(alerts)
new_count = (alerts["status"] == "New").sum()
review_count = (alerts["status"] == "Under Review").sum()
escalated_count = (alerts["status"] == "Escalated").sum()
closed_count = (alerts["status"] == "Closed").sum()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Alerts", total)
c2.metric("New", int(new_count))
c3.metric("Under Review", int(review_count))
c4.metric("Escalated", int(escalated_count))
c5.metric("Closed", int(closed_count))

st.divider()

# Filters
st.subheader("Alert Queue")

f1, f2, f3 = st.columns(3)

with f1:
    priority_filter = st.selectbox(
        "Priority",
        ["All", "High", "Medium", "Low"]
    )

with f2:
    status_filter = st.selectbox(
        "Status",
        ["All", "New", "Under Review", "Escalated", "Closed"]
    )

with f3:
    investigator_filter = st.selectbox(
        "Investigator",
        ["All"] + sorted(alerts["investigator"].fillna("Unassigned").astype(str).unique().tolist())
    )

filtered = alerts.copy()

if priority_filter != "All":
    filtered = filtered[filtered["priority"] == priority_filter]

if status_filter != "All":
    filtered = filtered[filtered["status"] == status_filter]

if investigator_filter != "All":
    filtered = filtered[
        filtered["investigator"].fillna("Unassigned").astype(str)
        == investigator_filter
    ]

display_columns = [
    "alert_id", "transaction_id", "risk_score",
    "priority", "status", "investigator", "decision"
]
display_columns = [c for c in display_columns if c in filtered.columns]

st.dataframe(
    filtered[display_columns].sort_values(
        "risk_score", ascending=False
    ),
    use_container_width=True,
    hide_index=True
)

st.download_button(
    "Download filtered alert queue",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name="alert_queue.csv",
    mime="text/csv"
)

st.divider()

# Investigation workspace
st.subheader("Investigation Workspace")

if filtered.empty:
    st.warning("No alerts match the selected filters.")
    st.stop()

alert_options = filtered["alert_id"].astype(str).tolist()

selected_id = st.selectbox(
    "Select an alert to investigate",
    alert_options
)

row = alerts[alerts["alert_id"].astype(str) == selected_id].iloc[0]

a, b, c = st.columns(3)
a.metric("Transaction ID", str(row["transaction_id"]))
b.metric("Risk Score", f'{float(row["risk_score"]):.4f}%')
c.metric("Priority", str(row["priority"]))

st.caption(
    f'Fraud probability: {float(row["fraud_probability"]):.6f} | '
    f'Created: {row.get("created_at", "Not available")}'
)

with st.form("investigation_form"):
    investigator = st.text_input(
        "Assigned Investigator",
        value=str(row.get("investigator", "Unassigned"))
    )

    status_options = [
        "New", "Under Review", "Escalated", "Closed"
    ]
    current_status = str(row.get("status", "New"))
    status_index = (
        status_options.index(current_status)
        if current_status in status_options else 0
    )

    status = st.selectbox(
        "Investigation Status",
        status_options,
        index=status_index
    )

    decision_options = [
        "Pending",
        "Confirmed Fraud",
        "False Positive",
        "Unable to Determine"
    ]
    current_decision = str(row.get("decision", "Pending"))
    decision_index = (
        decision_options.index(current_decision)
        if current_decision in decision_options else 0
    )

    decision = st.selectbox(
        "Investigation Decision",
        decision_options,
        index=decision_index
    )

    notes = st.text_area(
        "Investigation Notes",
        value=str(row.get("investigation_notes", "")),
        height=130,
        placeholder="Enter investigation observations and evidence..."
    )

    save = st.form_submit_button(
        "Save Investigation",
        type="primary"
    )

if save:

    investigator_clean = investigator.strip()
    notes_clean = notes.strip()

    # --------------------------------
    # INVESTIGATION VALIDATION
    # --------------------------------

    if not investigator_clean:
        st.error("Please enter an investigator name.")

    elif investigator_clean.lower() == "unassigned":
        st.error("Please assign this alert to a named investigator.")

    elif status in ["Escalated", "Closed"] and not notes_clean:
        st.error(
            f"Investigation notes are required when status is {status}."
        )

    elif decision in [
        "Confirmed Fraud",
        "False Positive",
        "Unable to Determine"
    ] and not notes_clean:
        st.error(
            "Supporting investigation notes are required "
            "for a final investigation decision."
        )

    elif status == "Closed" and decision == "Pending":
        st.error(
            "An alert cannot be closed while its decision is Pending. "
            "Select a final decision first."
        )

    else:

        mask = alerts["alert_id"].astype(str) == selected_id

        if not mask.any():
            st.error("Selected alert was not found.")

        else:

            old_row = alerts.loc[mask].iloc[0]

            new_values = {
                "investigator": investigator_clean,
                "status": status,
                "decision": decision,
                "investigation_notes": notes_clean
            }

            changed_fields = []

            for field, new_value in new_values.items():

                old_value = old_row.get(field, "")

                old_value = (
                    "" if pd.isna(old_value) else str(old_value)
                )

                new_value = str(new_value)

                if old_value != new_value:
                    changed_fields.append(
                        (field, old_value, new_value)
                    )

            if not changed_fields:

                st.info("No changes detected. Nothing to save.")

            else:

                changed_at = datetime.now().isoformat(
                    timespec="seconds"
                )

                for field, _, new_value in changed_fields:
                    alerts.loc[mask, field] = new_value

                alerts.loc[mask, "updated_at"] = changed_at

                audit_columns = [
                    "audit_id", "alert_id", "transaction_id",
                    "action", "field_name", "old_value",
                    "new_value", "changed_by", "changed_at"
                ]

                if AUDIT_FILE.exists():
                    audit_df = pd.read_csv(AUDIT_FILE)
                else:
                    audit_df = pd.DataFrame(columns=audit_columns)

                new_audit_records = []

                for field, old_value, new_value in changed_fields:

                    new_audit_records.append({
                        "audit_id": (
                            "AUD-" +
                            uuid.uuid4().hex[:12].upper()
                        ),
                        "alert_id": selected_id,
                        "transaction_id": str(old_row["transaction_id"]),
                        "action": "Investigation Updated",
                        "field_name": field,
                        "old_value": old_value,
                        "new_value": new_value,
                        "changed_by": investigator_clean,
                        "changed_at": changed_at
                    })

                new_audit_df = pd.DataFrame(
                    new_audit_records,
                    columns=audit_columns
                )

                # Save alert and audit history.
                alerts.to_csv(ALERT_FILE, index=False)

                audit_df = pd.concat(
                    [audit_df, new_audit_df],
                    ignore_index=True
                )

                audit_df.to_csv(AUDIT_FILE, index=False)

                st.success(
                    f"Investigation saved for {selected_id}. "
                    f"{len(new_audit_records)} audit entries created."
                )

                st.rerun()

st.caption(
    "Alert probabilities are model estimates, not confirmed fraud findings. "
    "Investigation decisions must be based on review and supporting evidence."
)


st.divider()
st.subheader("📋 Alert Audit History")

if AUDIT_FILE.exists():
    audit_history = pd.read_csv(AUDIT_FILE)

    if not audit_history.empty:
        selected_history = audit_history[
            audit_history["alert_id"].astype(str) == str(selected_id)
        ].copy()

        if not selected_history.empty:
            selected_history = selected_history.sort_values(
                "changed_at", ascending=False
            )

            st.metric("Recorded Changes", len(selected_history))

            st.dataframe(
                selected_history[
                    [
                        "changed_at",
                        "changed_by",
                        "field_name",
                        "old_value",
                        "new_value",
                        "action"
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No audit history available for this alert yet.")
    else:
        st.info("Audit log is currently empty.")
else:
    st.info("Audit log file has not been created yet.")
