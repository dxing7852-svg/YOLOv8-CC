# Ultralytics YOLO 🚀, GPL-3.0 license

# 使用延迟导入避免循环导入问题
def __getattr__(name):
    if name == 'classify':
        import ultralytics.yolo.v8.classify as classify_module
        return classify_module
    elif name == 'detect':
        import ultralytics.yolo.v8.detect as detect_module
        return detect_module
    elif name == 'segment':
        import ultralytics.yolo.v8.segment as segment_module
        return segment_module
    else:
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

__all__ = 'classify', 'segment', 'detect'
