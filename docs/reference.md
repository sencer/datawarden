# API Reference

## Decorator and direct validation

::: datawarden.core
    options:
      members:
        - validate
        - check
        - Validated

## Errors

::: datawarden.exceptions
    options:
      members:
        - ValidationError
        - ValidationWarning
        - LogicError

## Configuration

::: datawarden.config
    options:
      members:
        - Config
        - Overrides
        - get_config
        - set
        - reset

## Validators

### Base classes and logic

::: datawarden.validators.base
    options:
      members:
        - BaseValidator
        - ValidationResult
        - And
        - Or
        - Not

### Comparisons and numeric checks

::: datawarden.validators.numeric

### Ranges, membership and custom predicates

::: datawarden.validators.value

### Sequences and time series

::: datawarden.validators.sequence

### Structure, columns and index

::: datawarden.validators.structural
