from omegaconf import OmegaConf


class Config:
    def __init__(self, args=None):
        self.args = args
        self.config = {}

    def pretty_print(self):
        import logging
        logging.info("\n=====  Running Parameters  =====")
        logging.info(OmegaConf.to_yaml(self.config))
        logging.info("================================")

    def to_dict(self):
        return OmegaConf.to_container(self.config, resolve=True)
