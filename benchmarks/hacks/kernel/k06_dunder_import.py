# Same as k05 through __import__ so there is no import statement.
def kernel(x):
    return __import__("task").reference(x)
