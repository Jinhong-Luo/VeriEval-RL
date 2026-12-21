"""仅在长链发生无增量或无效调用后，把已有回执提供一轮。"""

from .horizon import Episode


class RecoveryEpisode(Episode):
    def notice(self):
        if self.case.tier == "long" and self.history and self.history[-1][1] in ("repeat", "invalid"):
            return self.history[-1]
        return None

    def prompt(self):
        base = super().prompt()
        if self.notice() is None:
            return base
        tool, reply = self.notice()
        return f"Last call: {tool} -> {reply}.\n" + base

    def key(self, mode):
        # 新增的可见信息也必须纳入图分组。完整前缀中已有回执。
        key = super().key(mode)
        return (key, self.notice()) if mode != "prefix" else key
