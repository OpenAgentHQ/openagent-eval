{#- Entries are printed as written; file names are never shown. -#}
{% for section in sections.values() %}
{% for category, definition in definitions.items() if category in section %}

### {{ definition["name"] }}

{% for text in section[category] %}
- {{ text[2:] if text[:2] in ("- ", "* ") else text }}
{% endfor %}
{% endfor %}
{% endfor %}

---{{ "\n\n" }}
