import streamlit as st
import pandas as pd
import json
import os
from datetime import datetime, date, timedelta
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Screen Time Tracker",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.xp-bar-container {
    background: #1e1e2e; border-radius: 12px; padding: 16px; margin-bottom: 12px;
}
.level-badge {
    display: inline-block; background: linear-gradient(135deg, #6c63ff, #48cae4);
    color: white; border-radius: 20px; padding: 4px 14px; font-weight: 700;
    font-size: 0.85rem; letter-spacing: 0.5px;
}
.streak-fire {
    font-size: 2rem; line-height: 1;
}
.badge-card {
    border-radius: 12px; padding: 12px; text-align: center;
    border: 2px solid; margin: 4px;
}
.badge-earned { background: #1a2a1a; border-color: #4caf50; }
.badge-locked { background: #1e1e1e; border-color: #444; opacity: 0.5; }
.metric-card {
    background: #1e1e2e; border-radius: 12px; padding: 16px;
    border-left: 4px solid #6c63ff;
}
.goal-over { color: #ff6b6b; font-weight: 700; }
.goal-under { color: #4caf50; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
DATA_FILE = "screen_time_data.json"

CATEGORIES = [
    "Social Media", "Work/Productivity", "Entertainment",
    "News", "Shopping", "Gaming", "Health/Fitness", "Other"
]

CATEGORY_COLORS = {
    "Social Media": "#FF6B6B", "Work/Productivity": "#4ECDC4",
    "Entertainment": "#45B7D1", "News": "#96CEB4", "Shopping": "#FFEAA7",
    "Gaming": "#DDA0DD", "Health/Fitness": "#98FB98", "Other": "#B0C4DE"
}

LEVEL_THRESHOLDS = [0, 100, 250, 500, 1000, 2000, 3500, 5000, 7500, 10000]
LEVEL_NAMES = [
    "Newbie", "Aware", "Mindful", "Focused", "Disciplined",
    "Balanced", "Zen Master", "Digital Sage", "Time Lord", "Screen Free Legend"
]

BADGES = {
    "first_log":    {"name": "First Step",     "desc": "Logged your first session",           "icon": "🌱"},
    "minimalist":   {"name": "Minimalist",      "desc": "Under 1h total screen time in a day", "icon": "🌿"},
    "screen_saver": {"name": "Screen Saver",    "desc": "Under 2h total screen time in a day", "icon": "🛡️"},
    "social_detox": {"name": "Social Detox",    "desc": "Under 30min social media in a day",   "icon": "🧘"},
    "goal_crusher": {"name": "Goal Crusher",    "desc": "Met all goals for a day",             "icon": "🎯"},
    "streak_3":     {"name": "3-Day Streak",    "desc": "3 consecutive days meeting goals",    "icon": "🔥"},
    "streak_7":     {"name": "Week Warrior",    "desc": "7-day streak",                        "icon": "⚡"},
    "streak_30":    {"name": "Month Master",    "desc": "30-day streak",                       "icon": "👑"},
    "level_5":      {"name": "Level 5",         "desc": "Reached level 5 – Disciplined",       "icon": "⭐"},
    "week_logged":  {"name": "Consistent",      "desc": "Logged 7 different days",             "icon": "📊"},
    "power_user":   {"name": "Power User",      "desc": "Logged 20 sessions total",            "icon": "💪"},
}

# ── Data helpers ──────────────────────────────────────────────────────────────
def load_data():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE) as f:
            return json.load(f)
    return {
        "sessions": [],
        "goals": {},
        "user": {
            "xp": 0,
            "level": 1,
            "streak": 0,
            "last_streak_date": None,
            "badges": [],
            "xp_log": [],
        }
    }


def save_data(data):
    with open(DATA_FILE, "w") as f:
        json.dump(data, f, indent=2, default=str)


def get_level(xp):
    level = 1
    for i, threshold in enumerate(LEVEL_THRESHOLDS):
        if xp >= threshold:
            level = i + 1
    return min(level, len(LEVEL_NAMES))


def get_xp_progress_pct(xp):
    lvl = get_level(xp)
    if lvl >= len(LEVEL_THRESHOLDS):
        return 100
    lo = LEVEL_THRESHOLDS[lvl - 1]
    hi = LEVEL_THRESHOLDS[lvl]
    return int((xp - lo) / (hi - lo) * 100)


def get_xp_to_next(xp):
    lvl = get_level(xp)
    if lvl >= len(LEVEL_THRESHOLDS):
        return 0
    return LEVEL_THRESHOLDS[lvl] - xp


def sessions_for_date(data, date_str):
    return [s for s in data["sessions"] if s["date"] == date_str]


def category_total(sessions, category):
    return sum(s["minutes"] for s in sessions if s["category"] == category)


def all_goals_met(data, date_str):
    goals = data.get("goals", {})
    if not goals:
        return False
    sessions = sessions_for_date(data, date_str)
    return all(category_total(sessions, cat) <= limit for cat, limit in goals.items())


def update_streak(data):
    today = str(date.today())
    yesterday = str(date.today() - timedelta(days=1))
    last = data["user"].get("last_streak_date")

    if last == today:
        return  # already updated today

    if all_goals_met(data, today):
        if last == yesterday:
            data["user"]["streak"] += 1
        elif last != today:
            data["user"]["streak"] = 1
        data["user"]["last_streak_date"] = today
    else:
        # Only reset if yesterday was already logged and goals weren't met
        if last and last < yesterday:
            data["user"]["streak"] = 0


def check_badges(data, today_str):
    earned = set(data["user"]["badges"])
    new_badges = []
    sessions = sessions_for_date(data, today_str)
    all_sessions = data["sessions"]

    def earn(badge_id):
        if badge_id not in earned:
            new_badges.append(badge_id)
            data["user"]["badges"].append(badge_id)

    if all_sessions:
        earn("first_log")

    total_today = sum(s["minutes"] for s in sessions)
    social_today = category_total(sessions, "Social Media")

    if sessions and total_today < 60:
        earn("minimalist")
    if sessions and total_today < 120:
        earn("screen_saver")
    if sessions and social_today < 30:
        earn("social_detox")
    if all_goals_met(data, today_str):
        earn("goal_crusher")

    streak = data["user"]["streak"]
    if streak >= 3:
        earn("streak_3")
    if streak >= 7:
        earn("streak_7")
    if streak >= 30:
        earn("streak_30")

    if get_level(data["user"]["xp"]) >= 5:
        earn("level_5")

    unique_days = len(set(s["date"] for s in all_sessions))
    if unique_days >= 7:
        earn("week_logged")
    if len(all_sessions) >= 20:
        earn("power_user")

    return new_badges


def award_xp(data, today_str, reason, amount):
    data["user"]["xp"] += amount
    data["user"]["level"] = get_level(data["user"]["xp"])
    data["user"]["xp_log"].append({
        "date": today_str, "reason": reason, "amount": amount
    })


# ── Sidebar nav ───────────────────────────────────────────────────────────────
st.sidebar.title("📱 Screen Time Tracker")
page = st.sidebar.radio(
    "Navigate",
    ["🏠 Dashboard", "➕ Log Time", "🎯 Goals", "📊 Stats", "🏆 Achievements"],
    label_visibility="collapsed"
)

data = load_data()
today_str = str(date.today())
today_sessions = sessions_for_date(data, today_str)
level = get_level(data["user"]["xp"])
xp_pct = get_xp_progress_pct(data["user"]["xp"])

# Sidebar XP summary
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Level {level}** · {LEVEL_NAMES[level-1]}")
st.sidebar.progress(xp_pct / 100)
st.sidebar.caption(f"{data['user']['xp']} XP · {get_xp_to_next(data['user']['xp'])} to next level")
st.sidebar.markdown(f"🔥 **{data['user']['streak']}** day streak")
st.sidebar.markdown(f"🏅 **{len(data['user']['badges'])}** badges earned")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Dashboard":
    st.title("🏠 Dashboard")
    st.caption(f"Today · {date.today().strftime('%A, %B %d %Y')}")

    col1, col2, col3, col4 = st.columns(4)
    total_today = sum(s["minutes"] for s in today_sessions)
    goals = data.get("goals", {})
    goals_set = len(goals)
    goals_met = sum(
        1 for cat, lim in goals.items() if category_total(today_sessions, cat) <= lim
    ) if goals else 0

    with col1:
        st.metric("⏱ Today's Screen Time",
                  f"{total_today // 60}h {total_today % 60}m",
                  delta=None)
    with col2:
        st.metric("🔥 Streak", f"{data['user']['streak']} days")
    with col3:
        st.metric("🎯 Goals Met", f"{goals_met}/{goals_set}" if goals_set else "No goals set")
    with col4:
        st.metric("⭐ XP", f"{data['user']['xp']}")

    st.markdown("---")

    left, right = st.columns([3, 2])

    with left:
        st.subheader("Today's Breakdown")
        if today_sessions:
            df = pd.DataFrame(today_sessions)
            cat_totals = df.groupby("category")["minutes"].sum().reset_index()
            cat_totals.columns = ["Category", "Minutes"]
            cat_totals["Hours"] = cat_totals["Minutes"].apply(lambda m: f"{m//60}h {m%60}m")

            fig = px.bar(
                cat_totals, x="Minutes", y="Category", orientation="h",
                color="Category",
                color_discrete_map=CATEGORY_COLORS,
                text="Hours",
                height=300,
            )
            fig.update_layout(
                showlegend=False, margin=dict(l=0, r=0, t=20, b=0),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#fafafa", yaxis_title=None, xaxis_title="Minutes"
            )
            fig.update_traces(textposition="outside")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No sessions logged today. Use **➕ Log Time** to get started!")

    with right:
        st.subheader("Goals Progress")
        if goals:
            for cat, limit in goals.items():
                used = category_total(today_sessions, cat)
                pct = min(used / limit, 1.0) if limit > 0 else 0
                label = f"{cat}: {used}m / {limit}m"
                color = "normal" if pct < 0.8 else ("off" if pct >= 1 else "normal")
                if pct >= 1.0:
                    st.markdown(f"🔴 **{label}** — over limit!")
                elif pct >= 0.8:
                    st.markdown(f"🟡 **{label}**")
                else:
                    st.markdown(f"🟢 **{label}**")
                st.progress(pct)
        else:
            st.info("Set goals in **🎯 Goals** to track progress here.")

        st.markdown("---")
        st.subheader("Level Progress")
        st.markdown(
            f'<span class="level-badge">Level {level} · {LEVEL_NAMES[level-1]}</span>',
            unsafe_allow_html=True
        )
        st.progress(xp_pct / 100)
        st.caption(f"{xp_pct}% · {get_xp_to_next(data['user']['xp'])} XP to next level")

    # Recent badges
    st.markdown("---")
    st.subheader("Recent Badges")
    if data["user"]["badges"]:
        recent = data["user"]["badges"][-6:]
        cols = st.columns(len(recent))
        for i, badge_id in enumerate(reversed(recent)):
            badge = BADGES.get(badge_id, {})
            with cols[i]:
                st.markdown(
                    f'<div class="badge-card badge-earned">'
                    f'<div style="font-size:2rem">{badge.get("icon","🏅")}</div>'
                    f'<div style="font-size:0.8rem;font-weight:700">{badge.get("name","")}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )
    else:
        st.info("Log sessions and meet goals to earn badges!")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: LOG TIME
# ══════════════════════════════════════════════════════════════════════════════
elif page == "➕ Log Time":
    st.title("➕ Log Screen Time")

    with st.form("log_form", clear_on_submit=True):
        col1, col2 = st.columns(2)
        with col1:
            app_name = st.text_input("App / Website", placeholder="e.g. Instagram, YouTube…")
            category = st.selectbox("Category", CATEGORIES)
        with col2:
            hours = st.number_input("Hours", min_value=0, max_value=23, value=0)
            mins = st.number_input("Minutes", min_value=0, max_value=59, value=15, step=5)
        log_date = st.date_input("Date", value=date.today(), max_value=date.today())
        notes = st.text_input("Notes (optional)", placeholder="e.g. work meeting, binge-watching…")
        submitted = st.form_submit_button("💾 Save Session", use_container_width=True)

    if submitted:
        total_mins = hours * 60 + mins
        if total_mins == 0:
            st.error("Please enter a duration greater than 0.")
        elif not app_name.strip():
            st.error("Please enter an app or website name.")
        else:
            session = {
                "id": len(data["sessions"]),
                "date": str(log_date),
                "app": app_name.strip(),
                "category": category,
                "minutes": total_mins,
                "notes": notes.strip(),
            }
            data["sessions"].append(session)

            # XP for logging
            today = str(date.today())
            existing_xp_dates = {e["date"] for e in data["user"]["xp_log"]}
            if today not in existing_xp_dates:
                award_xp(data, today, "Daily log", 10)

            update_streak(data)

            # Bonus XP for meeting goals that day
            if all_goals_met(data, today) and data.get("goals"):
                bonus_key = f"goal_bonus_{today}"
                if bonus_key not in existing_xp_dates:
                    streak_bonus = min(data["user"]["streak"] * 5, 50)
                    award_xp(data, bonus_key, "All goals met", 50 + streak_bonus)

            new_badges = check_badges(data, str(log_date))
            save_data(data)

            st.success(f"✅ Logged **{total_mins}m** of **{app_name}** ({category})")
            if new_badges:
                for b in new_badges:
                    badge = BADGES[b]
                    st.balloons()
                    st.success(f"🏅 New badge: **{badge['icon']} {badge['name']}** — {badge['desc']}")

    # Today's sessions table
    st.markdown("---")
    st.subheader(f"Sessions for {date.today().strftime('%b %d')}")
    view_date = st.date_input("View date", value=date.today(), max_value=date.today(), key="view_date")
    view_sessions = sessions_for_date(data, str(view_date))

    if view_sessions:
        df = pd.DataFrame(view_sessions)
        df["Duration"] = df["minutes"].apply(lambda m: f"{m//60}h {m%60}m" if m >= 60 else f"{m}m")
        display_cols = ["app", "category", "Duration", "notes"]
        st.dataframe(
            df[display_cols].rename(columns={"app": "App", "category": "Category", "notes": "Notes"}),
            use_container_width=True, hide_index=True
        )
        total = sum(s["minutes"] for s in view_sessions)
        st.caption(f"Total: **{total//60}h {total%60}m** across {len(view_sessions)} sessions")

        # Delete session
        with st.expander("🗑 Delete a session"):
            session_labels = [
                f"{s['app']} · {s['category']} · {s['minutes']}m" for s in view_sessions
            ]
            to_delete = st.selectbox("Select session to delete", session_labels)
            if st.button("Delete", type="secondary"):
                idx = session_labels.index(to_delete)
                sid = view_sessions[idx]["id"]
                data["sessions"] = [s for s in data["sessions"] if s["id"] != sid]
                save_data(data)
                st.success("Session deleted.")
                st.rerun()
    else:
        st.info("No sessions logged for this date.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: GOALS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🎯 Goals":
    st.title("🎯 Daily Goals")
    st.caption("Set daily limits per category. Meeting goals earns bonus XP and builds your streak.")

    goals = data.get("goals", {})

    st.subheader("Recommended Limits")
    recommendations = {
        "Social Media": 30, "Entertainment": 60, "Gaming": 60,
        "News": 20, "Shopping": 15,
    }
    rec_cols = st.columns(len(recommendations))
    for i, (cat, mins) in enumerate(recommendations.items()):
        rec_cols[i].metric(cat, f"{mins}m/day")

    st.markdown("---")
    st.subheader("Your Goals")

    with st.form("goals_form"):
        new_goals = {}
        cols = st.columns(2)
        for i, cat in enumerate(CATEGORIES):
            with cols[i % 2]:
                current = goals.get(cat, 0)
                enabled = st.checkbox(cat, value=cat in goals, key=f"check_{cat}")
                if enabled:
                    limit = st.slider(
                        f"Limit (min)", 5, 480, value=current or 60,
                        step=5, key=f"slider_{cat}",
                        label_visibility="collapsed"
                    )
                    new_goals[cat] = limit
        saved = st.form_submit_button("💾 Save Goals", use_container_width=True)

    if saved:
        data["goals"] = new_goals
        save_data(data)
        st.success(f"Goals saved! Tracking {len(new_goals)} categories.")

    # Show current goals summary
    if goals:
        st.markdown("---")
        st.subheader("Current Goals")
        df_goals = pd.DataFrame([
            {"Category": cat, "Daily Limit": f"{lim}m ({lim//60}h {lim%60}m)"}
            for cat, lim in goals.items()
        ])
        st.dataframe(df_goals, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: STATS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Stats":
    st.title("📊 Stats")

    if not data["sessions"]:
        st.info("No data yet. Log some sessions to see stats!")
        st.stop()

    df = pd.DataFrame(data["sessions"])
    df["date"] = pd.to_datetime(df["date"])

    tab1, tab2, tab3 = st.tabs(["Weekly View", "Category Breakdown", "Trends"])

    with tab1:
        st.subheader("Last 7 Days")
        last7 = date.today() - timedelta(days=6)
        df7 = df[df["date"] >= pd.Timestamp(last7)]

        if df7.empty:
            st.info("No data in the last 7 days.")
        else:
            daily = df7.groupby([df7["date"].dt.strftime("%a %b %d"), "category"])["minutes"].sum().reset_index()
            daily.columns = ["Date", "Category", "Minutes"]

            fig = px.bar(
                daily, x="Date", y="Minutes", color="Category",
                color_discrete_map=CATEGORY_COLORS, barmode="stack",
                height=350, title="Daily Screen Time by Category"
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#fafafa", legend=dict(orientation="h", y=-0.2)
            )
            st.plotly_chart(fig, use_container_width=True)

            # Goal lines
            goals = data.get("goals", {})
            if goals:
                total_goal = sum(goals.values())
                st.caption(f"Your combined daily goal: **{total_goal}m** ({total_goal//60}h {total_goal%60}m)")

    with tab2:
        st.subheader("All-Time Category Breakdown")
        col_range = st.selectbox("Time range", ["All time", "Last 30 days", "Last 7 days"])
        if col_range == "Last 7 days":
            dff = df[df["date"] >= pd.Timestamp(date.today() - timedelta(days=6))]
        elif col_range == "Last 30 days":
            dff = df[df["date"] >= pd.Timestamp(date.today() - timedelta(days=29))]
        else:
            dff = df

        if dff.empty:
            st.info("No data for selected range.")
        else:
            cat_sum = dff.groupby("category")["minutes"].sum().reset_index()
            cat_sum.columns = ["Category", "Minutes"]
            cat_sum["Hours"] = (cat_sum["Minutes"] / 60).round(1)

            c1, c2 = st.columns(2)
            with c1:
                fig = px.pie(
                    cat_sum, values="Minutes", names="Category",
                    color="Category", color_discrete_map=CATEGORY_COLORS,
                    height=320
                )
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", font_color="#fafafa",
                    margin=dict(t=30, b=0, l=0, r=0)
                )
                st.plotly_chart(fig, use_container_width=True)
            with c2:
                cat_sum_sorted = cat_sum.sort_values("Minutes", ascending=False)
                st.dataframe(
                    cat_sum_sorted.assign(
                        **{"Total Time": cat_sum_sorted["Minutes"].apply(
                            lambda m: f"{m//60}h {m%60}m"
                        )}
                    )[["Category", "Total Time", "Hours"]],
                    use_container_width=True, hide_index=True
                )

    with tab3:
        st.subheader("Daily Total Trend")
        daily_total = df.groupby(df["date"].dt.strftime("%Y-%m-%d"))["minutes"].sum().reset_index()
        daily_total.columns = ["Date", "Minutes"]
        daily_total = daily_total.sort_values("Date")
        daily_total["7-Day Avg"] = daily_total["Minutes"].rolling(7, min_periods=1).mean().round(0)

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=daily_total["Date"], y=daily_total["Minutes"],
            name="Daily Total", marker_color="#6c63ff", opacity=0.6
        ))
        fig.add_trace(go.Scatter(
            x=daily_total["Date"], y=daily_total["7-Day Avg"],
            name="7-Day Avg", line=dict(color="#48cae4", width=2)
        ))
        goals = data.get("goals", {})
        if goals:
            total_goal = sum(goals.values())
            fig.add_hline(
                y=total_goal, line_dash="dash", line_color="#ff6b6b",
                annotation_text=f"Daily Goal ({total_goal}m)"
            )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#fafafa", height=350, legend=dict(orientation="h", y=-0.2),
            xaxis_title="Date", yaxis_title="Minutes"
        )
        st.plotly_chart(fig, use_container_width=True)

        # Top apps
        st.subheader("Top Apps / Websites")
        top_apps = df.groupby("app")["minutes"].sum().reset_index()
        top_apps.columns = ["App", "Minutes"]
        top_apps = top_apps.sort_values("Minutes", ascending=False).head(10)
        top_apps["Time"] = top_apps["Minutes"].apply(lambda m: f"{m//60}h {m%60}m")

        fig2 = px.bar(
            top_apps, x="Minutes", y="App", orientation="h",
            color="Minutes", color_continuous_scale="Viridis",
            text="Time", height=350
        )
        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#fafafa", showlegend=False, coloraxis_showscale=False,
            yaxis_title=None, margin=dict(l=0, r=0, t=20, b=0)
        )
        fig2.update_traces(textposition="outside")
        st.plotly_chart(fig2, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: ACHIEVEMENTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🏆 Achievements":
    st.title("🏆 Achievements")

    # Level card
    c1, c2 = st.columns([2, 3])
    with c1:
        st.markdown(f"### Level {level}")
        st.markdown(f"**{LEVEL_NAMES[level-1]}**")
        st.progress(xp_pct / 100)
        st.caption(f"{data['user']['xp']} XP total · {get_xp_to_next(data['user']['xp'])} to Level {level+1}")

        if level < len(LEVEL_NAMES):
            st.caption(f"Next level: **{LEVEL_NAMES[level]}**")

    with c2:
        # Level roadmap
        levels_df = pd.DataFrame({
            "Level": list(range(1, len(LEVEL_NAMES)+1)),
            "Name": LEVEL_NAMES,
            "XP Required": LEVEL_THRESHOLDS,
        })
        current_marker = [
            "★ Current" if i+1 == level else ""
            for i in range(len(LEVEL_NAMES))
        ]
        levels_df["Status"] = [
            "✅ Reached" if data['user']['xp'] >= t else ("🔵 Current" if i+1 == level else "🔒 Locked")
            for i, t in enumerate(LEVEL_THRESHOLDS)
        ]
        st.dataframe(levels_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Badges")
    earned_set = set(data["user"]["badges"])
    earned_count = len(earned_set)
    st.caption(f"{earned_count}/{len(BADGES)} badges earned")

    cols_per_row = 4
    badge_items = list(BADGES.items())
    for row_start in range(0, len(badge_items), cols_per_row):
        row_badges = badge_items[row_start:row_start + cols_per_row]
        cols = st.columns(cols_per_row)
        for i, (badge_id, badge) in enumerate(row_badges):
            earned = badge_id in earned_set
            css_class = "badge-earned" if earned else "badge-locked"
            lock_overlay = "" if earned else '<div style="font-size:1.2rem">🔒</div>'
            with cols[i]:
                st.markdown(
                    f'<div class="badge-card {css_class}">'
                    f'<div style="font-size:2rem">{badge["icon"]}</div>'
                    f'{lock_overlay}'
                    f'<div style="font-size:0.85rem;font-weight:700;margin-top:4px">{badge["name"]}</div>'
                    f'<div style="font-size:0.7rem;color:#aaa;margin-top:2px">{badge["desc"]}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

    # XP history
    if data["user"]["xp_log"]:
        st.markdown("---")
        st.subheader("XP History")
        xp_df = pd.DataFrame(data["user"]["xp_log"])
        xp_df["date"] = pd.to_datetime(xp_df["date"].str[:10])
        xp_by_day = xp_df.groupby(xp_df["date"].dt.strftime("%Y-%m-%d"))["amount"].sum().reset_index()
        xp_by_day.columns = ["Date", "XP Earned"]
        xp_by_day["Cumulative XP"] = xp_by_day["XP Earned"].cumsum()

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=xp_by_day["Date"], y=xp_by_day["XP Earned"],
            name="Daily XP", marker_color="#6c63ff", opacity=0.7
        ))
        fig.add_trace(go.Scatter(
            x=xp_by_day["Date"], y=xp_by_day["Cumulative XP"],
            name="Total XP", line=dict(color="#48cae4", width=2), yaxis="y2"
        ))
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#fafafa", height=300,
            yaxis=dict(title="Daily XP"),
            yaxis2=dict(title="Total XP", overlaying="y", side="right"),
            legend=dict(orientation="h", y=-0.2)
        )
        st.plotly_chart(fig, use_container_width=True)

    # Streaks & personal records
    st.markdown("---")
    st.subheader("Personal Records")
    all_sessions = data["sessions"]
    if all_sessions:
        df_pr = pd.DataFrame(all_sessions)
        df_pr["date"] = pd.to_datetime(df_pr["date"])
        daily_totals = df_pr.groupby(df_pr["date"].dt.strftime("%Y-%m-%d"))["minutes"].sum()
        r1, r2, r3 = st.columns(3)
        r1.metric("Best Day (lowest)", f"{daily_totals.min()}m" if not daily_totals.empty else "—")
        r2.metric("Total Sessions Logged", len(all_sessions))
        r3.metric("Days Tracked", len(daily_totals))
    else:
        st.info("Log sessions to see personal records.")
