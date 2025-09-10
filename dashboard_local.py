import streamlit as st
import pandas as pd
import numpy as np
import time, os
import altair as alt
from datetime import datetime, timedelta

# ----------------- 🔹 Page Config -----------------
st.set_page_config(page_title="Smart Water Dashboard", layout="wide")
st.title("💧 Smart Water Monitoring — College Project Edition")

OUTDIR = "sim_data"
auto_refresh = True   # default auto refresh
BILL_RATE_PER_100L = 10.0  # ₹10 per 100 liters (adjustable)
LEAK_LPM_THRESHOLD = 0.5  # L/min considered suspicious if continuous
LEAK_DURATION_S = 10 * 60  # 10 minutes in seconds

# ----------------- 🔹 Sidebar: Mode & House selection -----------------
st.sidebar.header("View & Controls")
view_mode = st.sidebar.radio("Choose View", ["User View", "Water Department View"], index=0)

# For demo convenience detect houses automatically from filenames like 'home1_kitchen.csv'
def detect_houses():
    houses = set()
    if os.path.exists(OUTDIR):
        for fname in os.listdir(OUTDIR):
            if fname.endswith(".csv") and "_" in fname:
                houses.add(fname.split("_")[0])
    return sorted(houses)

houses = detect_houses()

# ----------------- 🔹 Demo Data Generator -----------------
st.sidebar.markdown("---")
st.sidebar.subheader("⚡ Demo: Generate Sample Data")

if st.sidebar.button("Generate Demo Data for Houses"):
    os.makedirs(OUTDIR, exist_ok=True)
    demo_houses = ["home1", "home2", "home3"]
    taps_per_house = ["kitchen", "shower", "bathroom"]

    now = datetime.now()
    for house in demo_houses:
        for tap in taps_per_house:
            timestamps = [now - timedelta(minutes=5*i) for i in reversed(range(288))]  # 24h, every 5 min
            lpm_values = [max(0, 0.2 + 0.8 * (0.5 + 0.5*np.random.rand())) for _ in range(288)]
            liters = []
            cum = 0
            for i in range(len(lpm_values)):
                cum += lpm_values[i]*5/60  # 5 min interval
                liters.append(round(cum,2))
            df_demo = pd.DataFrame({
                "ts": [int(t.timestamp()) for t in timestamps],
                "lpm": lpm_values,
                "liters": liters
            })
            path = os.path.join(OUTDIR, f"{house}_{tap}.csv")
            df_demo.to_csv(path, index=False)
    st.success("Demo data generated for 3 houses (home1, home2, home3) with 3 taps each!")


# If in user view, allow selecting house (or pick first available)
if view_mode == "User View":
    if houses:
        chosen_house = st.sidebar.selectbox("Select household (demo)", houses, index=0)
    else:
        chosen_house = None

# ----------------- 🔹 Helpers -----------------
def read_tap_csv(path):
    try:
        df = pd.read_csv(path)
        if "ts" in df.columns:
            df["ts"] = pd.to_datetime(df["ts"], unit="s")
        return df
    except Exception:
        return pd.DataFrame()

def get_house_taps(prefix):
    """Return list of tap names for a given house prefix (e.g., 'home1')"""
    taps = []
    if os.path.exists(OUTDIR):
        for fname in os.listdir(OUTDIR):
            if fname.startswith(prefix + "_") and fname.endswith(".csv"):
                taps.append(fname[len(prefix)+1:-4])
    return sorted(taps)

def house_total_liters(prefix):
    total = 0.0
    taps = get_house_taps(prefix)
    for tap in taps:
        path = os.path.join(OUTDIR, f"{prefix}_{tap}.csv")
        df = read_tap_csv(path)
        if not df.empty and "liters" in df.columns:
            total += df["liters"].iloc[-1]
    return total

def house_today_vs_yesterday(prefix):
    """Return (today_total, yesterday_total) using daily max cumulative liters if available"""
    taps = get_house_taps(prefix)
    # combine per-tap latest cumulative into a single series per timestamp by taking max across taps
    records = []
    for tap in taps:
        path = os.path.join(OUTDIR, f"{prefix}_{tap}.csv")
        df = read_tap_csv(path)
        if df.empty:
            continue
        # use cumulative liters and timestamp
        df_sub = df[["ts", "liters"]].copy()
        records.append(df_sub)
    if not records:
        return None, None
    combined = pd.concat(records).sort_values("ts")
    # At each timestamp there might be multiple entries; take max liters per ts (approx)
    combined = combined.groupby("ts")["liters"].max().reset_index()
    combined["date"] = combined["ts"].dt.date
    daily = combined.groupby("date")["liters"].max().sort_index()
    if daily.empty:
        return None, None
    today = daily.iloc[-1] if len(daily) >= 1 else None
    yesterday = daily.iloc[-2] if len(daily) >= 2 else None
    return float(today) if today is not None else None, float(yesterday) if yesterday is not None else None

def society_totals_and_leaderboard():
    h = detect_houses()
    totals = []
    for house in h:
        total = house_total_liters(house)
        totals.append({"House": house, "Total Liters": total, "Estimated Bill (₹)": total/100.0 * BILL_RATE_PER_100L})
    df = pd.DataFrame(totals).sort_values("Total Liters", ascending=False).reset_index(drop=True)
    society_total = df["Total Liters"].sum() if not df.empty else 0.0
    society_bill = df["Estimated Bill (₹)"].sum() if not df.empty else 0.0
    return df, society_total, society_bill

def detect_leak_in_tap(path):
    """Simple leak heuristic: check for continuous time windows where lpm > threshold for >= LEAK_DURATION_S"""
    df = read_tap_csv(path)
    if df.empty or "lpm" not in df.columns or "ts" not in df.columns:
        return False, None
    df = df.sort_values("ts").reset_index(drop=True)
    # Find segments where lpm > threshold
    df["above"] = df["lpm"] > LEAK_LPM_THRESHOLD
    # accumulate durations where 'above' is True consecutively
    max_continuous = 0
    current_start = None
    for i, row in df.iterrows():
        if row["above"]:
            if current_start is None:
                current_start = row["ts"]
            # else continue
        else:
            if current_start is not None:
                duration = (row["ts"] - current_start).total_seconds()
                if duration > max_continuous:
                    max_continuous = duration
                current_start = None
    # if ended while still above
    if current_start is not None:
        duration = (df["ts"].iloc[-1] - current_start).total_seconds()
        if duration > max_continuous:
            max_continuous = duration
    return (max_continuous >= LEAK_DURATION_S), max_continuous if max_continuous > 0 else None

def download_df_as_csv_bytes(df, filename="data.csv"):
    return df.to_csv(index=False).encode("utf-8")

# ----------------- 🔹 UI: User View (Tabs) -----------------
if view_mode == "User View":
    st.header("🏠 Household Dashboard (User View)")
    if not houses:
        st.info("No household data available in 'sim_data/'. Run the simulator first.")
    elif not chosen_house:
        st.info("Select a household from the sidebar.")
    else:
        house_prefix = chosen_house
        taps = get_house_taps(house_prefix)
        if not taps:
            st.info(f"No taps found for {house_prefix}.")
        else:
            # Tabs: Overview | Trends | Suggestions | Export
            tab_overview, tab_trends, tab_suggestions, tab_export = st.tabs(["Overview", "Trends", "Suggestions", "Export"])

            # ---------- Overview ----------
            with tab_overview:
                st.subheader(f"Overview — {house_prefix}")

                # Quick stats
                today_total, yesterday_total = house_today_vs_yesterday(house_prefix)
                total = house_total_liters(house_prefix)
                est_bill = total / 100.0 * BILL_RATE_PER_100L

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Today's Total (approx.)", f"{today_total:.2f} L" if today_total else "N/A")
                c2.metric("Yesterday's Total (approx.)", f"{yesterday_total:.2f} L" if yesterday_total else "N/A")
                c3.metric("Cumulative Total", f"{total:.2f} L")
                c4.metric("Estimated Bill", f"₹ {est_bill:.2f}")

                # Comparisons
                st.markdown("**Comparisons**")
                comps = []
                if today_total is not None and yesterday_total is not None:
                    pct = (today_total / yesterday_total * 100.0) if yesterday_total > 0 else None
                    if pct is not None:
                        st.info(f"Today is {pct:.1f}% of yesterday's usage.")
                # Society comparison (if multiple houses)
                if len(houses) > 1:
                    df_soc, society_total, _ = society_totals_and_leaderboard()
                    society_avg = society_total / len(houses) if len(houses) > 0 else 0.0
                    st.write(f"Society average total per household: **{society_avg:.2f} L**")
                    user_pct_of_avg = (total / society_avg * 100.0) if society_avg > 0 else None
                    if user_pct_of_avg is not None:
                        st.write(f"Your house uses **{user_pct_of_avg:.1f}%** of the society average.")

                # Leak detection summary (per-house quick check)
                any_leaks = []
                for tap in taps:
                    path = os.path.join(OUTDIR, f"{house_prefix}_{tap}.csv")
                    leak, dur = detect_leak_in_tap(path)
                    if leak:
                        any_leaks.append((tap, dur))
                if any_leaks:
                    st.error("🚨 Leak suspected in the following taps:")
                    for tap, dur in any_leaks:
                        st.write(f"- **{tap.capitalize()}** — continuous high flow for ~{int(dur/60)} min")
                else:
                    st.success("No obvious leaks detected (heuristic).")

            # ---------- Trends ----------
            with tab_trends:
                st.subheader("Trends")
                # display per-tap charts
                for tap in taps:
                    path = os.path.join(OUTDIR, f"{house_prefix}_{tap}.csv")
                    df = read_tap_csv(path)
                    if df.empty:
                        st.info(f"No data for {tap}.")
                        continue
                    df = df.sort_values("ts").reset_index(drop=True)
                    st.markdown(f"**{tap.capitalize()}**")
                    chart = (
                        alt.Chart(df)
                        .mark_line(point=False)
                        .encode(
                            x=alt.X("ts:T", title="Time"),
                            y=alt.Y("lpm:Q", title="Flow (L/min)"),
                            tooltip=["ts:T", "lpm:Q", "liters:Q"]
                        )
                        .properties(height=250)
                    )
                    st.altair_chart(chart, use_container_width=True)

            # ---------- Suggestions ----------
            with tab_suggestions:
                st.subheader("Smart Suggestions")
                # Provide actionable suggestions aggregated across taps
                suggestions_global = []
                for tap in taps:
                    path = os.path.join(OUTDIR, f"{house_prefix}_{tap}.csv")
                    df = read_tap_csv(path)
                    if df.empty or len(df) < 6:
                        continue
                    recent = df.tail(30)
                    avg_lpm = df["lpm"].mean()
                    latest = df["lpm"].iloc[-1]
                    # spike
                    if latest > avg_lpm * 1.8 and latest > 1.0:
                        suggestions_global.append(f"⚠️ {tap.capitalize()} has a recent spike ({latest:.2f} L/min). Check usage.")
                    # irregular
                    if recent["lpm"].std() > avg_lpm and avg_lpm > 0:
                        suggestions_global.append(f"🔎 {tap.capitalize()} shows bursty usage — consider checking fittings.")
                    # leak
                    leak, dur = detect_leak_in_tap(path)
                    if leak:
                        suggestions_global.append(f"🚨 Leak suspected in {tap.capitalize()} (continuous for ~{int(dur/60)} min).")

                if suggestions_global:
                    for s in suggestions_global:
                        st.markdown(f"- {s}")
                else:
                    st.success("All systems look normal. Keep conserving! ✅")

            # ---------- Export ----------
            with tab_export:
                st.subheader("Export Data / Reports")
                # Offer per-tap CSV downloads and combined house CSV
                combined_records = []
                for tap in taps:
                    path = os.path.join(OUTDIR, f"{house_prefix}_{tap}.csv")
                    df = read_tap_csv(path)
                    if df.empty:
                        continue
                    df2 = df.copy()
                    df2["tap"] = tap
                    combined_records.append(df2)
                    # per-tap download
                    st.write(f"Tap: **{tap}**")
                    st.download_button(
                        label=f"Download {tap} CSV",
                        data=download_df_as_csv_bytes(df, filename=f"{house_prefix}_{tap}.csv"),
                        file_name=f"{house_prefix}_{tap}.csv",
                        mime="text/csv"
                    )
                if combined_records:
                    combined = pd.concat(combined_records).sort_values("ts")
                    st.download_button(
                        label=f"Download combined house CSV ({house_prefix})",
                        data=download_df_as_csv_bytes(combined, filename=f"{house_prefix}_combined.csv"),
                        file_name=f"{house_prefix}_combined.csv",
                        mime="text/csv"
                    )

# ----------------- 🔹 UI: Water Department View -----------------
else:
    st.header("🏙️ Water Department — Society Dashboard")
    if not houses:
        st.info("No household data available in 'sim_data/'. Run the simulator first.")
    else:
        df_soc, society_total, society_bill = society_totals_and_leaderboard()
        # Top-level metrics
        c1, c2, c3 = st.columns([2, 2, 2])
        c1.metric("Total Society Usage", f"{society_total:.2f} L")
        c2.metric("Households Reporting", len(houses))
        c3.metric("Estimated Society Bill", f"₹ {society_bill:.2f}")

        st.markdown("---")

        # Leaderboard and summary
        st.subheader("🏆 Consumption Leaderboard")
        # Show top 5 and bottom 3
        st.dataframe(df_soc, use_container_width=True)

        # Bar chart
        chart = (
            alt.Chart(df_soc)
            .mark_bar()
            .encode(
                x=alt.X("House:N", sort="-y", title="Household"),
                y=alt.Y("Total Liters:Q", title="Total Usage (L)"),
                tooltip=["House", "Total Liters"]
            )
            .properties(height=400)
        )
        st.altair_chart(chart, use_container_width=True)

        # Top & Bottom
        if not df_soc.empty:
            top3 = df_soc.head(3)
            bottom3 = df_soc.tail(3).sort_values("Total Liters")
            st.write("Top 3 consumers:")
            st.write(top3[["House", "Total Liters"]])
            st.write("Most efficient / lowest consumption (bottom 3):")
            st.write(bottom3[["House", "Total Liters"]])

        # Drill-down option
        st.markdown("---")
        st.subheader("🔎 Drill Down into a Household (Department)")
        chosen_house_dept = st.selectbox("Select a house to inspect", houses)
        if chosen_house_dept:
            # Reuse the household renderer but show a compact overview + trends
            st.markdown(f"### Details for **{chosen_house_dept}**")
            render_taps = get_house_taps(chosen_house_dept)
            if not render_taps:
                st.info("No taps/data for this house.")
            else:
                # quick metrics
                tot = house_total_liters(chosen_house_dept)
                bill = tot / 100.0 * BILL_RATE_PER_100L
                st.metric("House Total (cumulative)", f"{tot:.2f} L", delta=f"₹ {bill:.2f}")
                # show per-tap mini charts side-by-side
                cols = st.columns(len(render_taps))
                for i, tap in enumerate(render_taps):
                    path = os.path.join(OUTDIR, f"{chosen_house_dept}_{tap}.csv")
                    df = read_tap_csv(path)
                    if df.empty:
                        cols[i].info(f"No data for {tap}")
                        continue
                    df = df.sort_values("ts").reset_index(drop=True)
                    chart = (
                        alt.Chart(df)
                        .mark_line()
                        .encode(x="ts:T", y="lpm:Q", tooltip=["ts:T", "lpm:Q", "liters:Q"])
                        .properties(height=150)
                    )
                    cols[i].altair_chart(chart, use_container_width=True)

        # Export society-level report
        st.markdown("---")
        st.subheader("Export Society Data")
        # Build combined table of all data
        records = []
        for fname in os.listdir(OUTDIR):
            if fname.endswith(".csv") and "_" in fname:
                prefix, tapname_csv = fname.split("_", 1)
                tapname = tapname_csv[:-4]
                df = read_tap_csv(os.path.join(OUTDIR, fname))
                if df.empty:
                    continue
                tmp = df.copy()
                tmp["house"] = prefix
                tmp["tap"] = tapname
                records.append(tmp)
        if records:
            combined_all = pd.concat(records).sort_values(["house", "ts"])
            st.download_button(
                label="Download Full Society CSV",
                data=download_df_as_csv_bytes(combined_all, filename="society_all_data.csv"),
                file_name="society_all_data.csv",
                mime="text/csv"
            )

# ----------------- 🔹 Auto Refresh (light) -----------------
if auto_refresh:
    # gentle sleep so UI stays responsive; small countdown
    try:
        with st.empty():
            for secs in range(2, 0, -1):
                st.info(f"🔄 Auto-refreshing in {secs} sec...")
                time.sleep(1)
        try:
            st.experimental_rerun()
        except Exception:
            pass
    except Exception:
        # if UI can't update (rare), skip
        pass
