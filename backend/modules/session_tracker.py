import time

BREAK_EVERY   = 20 * 60   # 20 minutes
LONG_SESSION  = 60 * 60   # 1 hour


def _fmt(sec: float) -> str:
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s   = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m"
    return f"{m}m {s:02d}s"


class SessionTracker:
    def __init__(self):
        self.start         = time.time()
        self.last_break    = time.time()
        self.break_count   = 0

    def mark_break(self):
        self.last_break  = time.time()
        self.break_count += 1

    def status(self) -> dict:
        now          = time.time()
        elapsed      = now - self.start
        since_break  = now - self.last_break
        to_break     = max(0, BREAK_EVERY - since_break)
        break_due    = since_break >= BREAK_EVERY
        long_session = elapsed >= LONG_SESSION

        if long_session:
            alert, msg = "long_session", f"🕐 {_fmt(elapsed)} of screen time. Take a proper break!"
        elif break_due:
            alert, msg = "break_due",    "⏰ 20 minutes up — look 20 feet away for 20 seconds!"
        else:
            alert, msg = "none",         ""

        return {
            "screen_time":     _fmt(elapsed),
            "since_last_break": _fmt(since_break),
            "time_to_break":   _fmt(to_break),
            "break_count":     self.break_count,
            "break_due":       break_due,
            "long_session":    long_session,
            "alert":           alert,
            "message":         msg,
        }
