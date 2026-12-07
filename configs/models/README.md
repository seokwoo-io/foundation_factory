# Per-model deployment overrides

`configs/models/<model id>.yaml` is deep-merged onto `models/manifests/<model id>.yaml`
when the registry loads. Use it for site-specific choices, not to describe the model:

```yaml
# configs/models/tahoe-x1.yaml
default_variant: 3b
runtime:
  idle_ttl_s: 1800
resources:
  gpu: {memory_mb: 30000}
```

`enabled: false` hides a model from agents.
