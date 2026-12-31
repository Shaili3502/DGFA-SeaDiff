from src.trainer import Trainer


def train(config, resume=None):
    trainer = Trainer(config, resume=resume)
    trainer.train()
    print('training complete')


def test(config):
    trainer = Trainer(config)
    trainer.test()
    print('testing complete')
