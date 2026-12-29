"""Remove the training rows that synthcity keeps in a trained plugin (ARF, BayesianNetwork, GREAT, NFlow)."""


def forget_rows(plugin):
    """Drop the columns in the two schemas of the plugin. Sampling uses only the limits and the choices."""
    for schema in (plugin._schema, plugin._training_schema):
        for column in schema.domain.values():
            column.data = None
            column.marginal_distribution = None
            if getattr(column, "choices", None):   # the order can be the order of the rows
                column.choices = sorted(column.choices, key=lambda label: (type(label).__name__, label))
