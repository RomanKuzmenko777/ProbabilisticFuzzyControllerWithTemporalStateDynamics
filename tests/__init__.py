def load_tests(loader, standard_tests, pattern):
    from tests.public_suite import test_names
    return loader.loadTestsFromNames(test_names())
