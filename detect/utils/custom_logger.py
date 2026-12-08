import logging



def create_logger(log_file, level=logging.INFO):
    log = logging.getLogger('logger')
    formatter = logging.Formatter(
        "[%(asctime)s][%(filename)15s][line:%(lineno)4d][%(levelname)8s] %(message)s"
    )
    fh = logging.FileHandler(log_file)
    sh = logging.StreamHandler()

    fh.setFormatter(formatter)
    sh.setFormatter(formatter)

    log.setLevel(level)

    log.addHandler(fh)
    log.addHandler(sh)

    log.propagate = False
    return log