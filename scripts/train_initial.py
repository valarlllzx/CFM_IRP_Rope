from scripts.train_common import parser, train


if __name__ == "__main__":
    train(parser(refine=False).parse_args())
