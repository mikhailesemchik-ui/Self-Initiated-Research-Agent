# Deprecated: Gradio UI

> **Warning**: This Gradio UI is deprecated in favor of the HTMX-based web interface.

## Migration Notice

The Gradio-based UI (`app.py`) will be removed in version 1.0.0.

## Recommended Alternative

Please use the HTMX web interface at:
- **Development**: http://localhost:8000/
- **API Documentation**: http://localhost:8000/api/docs

## Why We're Deprecating

1. **Simpler Architecture**: HTMX provides a cleaner, more maintainable frontend
2. **Better Performance**: Server-rendered HTML with progressive enhancement
3. **Reduced Dependencies**: No need for Gradio's heavy client-side JS
4. **Consistent API**: Same FastAPI backend for both API and web interface

## Timeline

- **Current**: Both interfaces available
- **v0.9.0**: Gradio UI marked as deprecated (this notice)
- **v1.0.0**: Gradio UI will be removed

## Questions?

If you have dependencies on the Gradio UI, please open an issue to discuss migration options.
