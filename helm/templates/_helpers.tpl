{{/*
Chart-wide name prefix: the release name when it already contains the chart
name (e.g. release "capstone"), else "<release>-<chart>" (e.g. "foo-capstone").
Service/DNS names are derived from this, so keep it stable once deployed.
*/}}
{{- define "capstone.fullname" -}}
{{- $name := .Chart.Name -}}
{{- if contains $name .Release.Name -}}
{{- .Release.Name -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name $name -}}
{{- end -}}
{{- end -}}

{{- define "capstone.chroma.fullname" -}}
{{- printf "%s-chroma" (include "capstone.fullname" .) -}}
{{- end -}}

{{- define "capstone.modelService.fullname" -}}
{{- printf "%s-model-service" (include "capstone.fullname" .) -}}
{{- end -}}

{{- define "capstone.ui.fullname" -}}
{{- printf "%s-ui" (include "capstone.fullname" .) -}}
{{- end -}}

{{/* Common labels; per-component templates add app.kubernetes.io/component. */}}
{{- define "capstone.labels" -}}
app.kubernetes.io/name: {{ .Chart.Name }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end -}}
