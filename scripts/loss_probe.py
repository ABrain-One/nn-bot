"""Experimental inference node that pauses the executor after publishing a result."""

import os
from time import sleep, time_ns

from ab.bot.runtime import message_stamp_ns
from ab.bot.port import InferenceNode, main


class ProbeNode(InferenceNode):
    next_stamp = None
    remaining = 16
    pause_ms = int(os.environ["NN_BOT_PAUSE_MS"])

    def on_image(self, message):
        super().on_image(message)
        stamp = message_stamp_ns(message)
        if self.next_stamp is None:
            self.next_stamp = stamp + 4_200_000_000
        if self.remaining and stamp >= self.next_stamp:
            start = time_ns()
            if self.pause_ms:
                sleep(self.pause_ms / 1000)
            print("PROBE", stamp, start, time_ns(), flush=True)
            self.next_stamp += 500_000_000
            self.remaining -= 1


if __name__ == "__main__":
    raise SystemExit(main(node_factory=ProbeNode))
