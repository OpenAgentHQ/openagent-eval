Boolean values in corpus metadata timestamp fields are no longer read as Unix timestamps, so documents with `updated_at: true` are not reported as stale. (#659) (@DBrotkatze)
