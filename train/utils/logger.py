import logging
from pytorch_lightning.utilities.rank_zero import rank_zero_only


class RankFilter(logging.Filter):
    """
    只允许 Rank 0 的记录通过的过滤器
    """
    def filter(self, record):
        return getattr(rank_zero_only, "rank", 0) == 0


def create_logger(log_file, level=logging.INFO):
    log = logging.getLogger('logger')
    formatter = logging.Formatter(
        "[%(asctime)s][%(filename)15s][line:%(lineno)4d][%(levelname)8s] %(message)s"
    )
    fh = logging.FileHandler(log_file)
    sh = logging.StreamHandler()

    rank_filter = RankFilter()
    fh.addFilter(rank_filter)
    sh.addFilter(rank_filter)

    fh.setFormatter(formatter)
    sh.setFormatter(formatter)

    log.setLevel(level)

    log.addHandler(fh)
    log.addHandler(sh)

    log.propagate = False
    return log