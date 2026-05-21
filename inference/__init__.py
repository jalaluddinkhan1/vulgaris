from .streaming import StreamingInference

def __getattr__(name):
    if name == 'InferenceServer':
        from .server import InferenceServer
        return InferenceServer
    raise AttributeError(name)
