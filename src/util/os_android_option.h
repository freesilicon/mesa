/*
 * Copyright © 2026 FreeSilicon Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef OS_ANDROID_OPTION_H
#define OS_ANDROID_OPTION_H

#include "simple_mtx.h"

#ifdef __cplusplus
extern "C" {
#endif

struct hash_table;

/* PROP_VALUE_MAX, which is only defined on Android. */
#define OS_ANDROID_PROP_VALUE_MAX 92

/* Same as __system_property_get(): returns the length of the value, which is 0
 * if the property doesn't exist.
 */
typedef int (*os_android_property_get)(const char *name, char *value);

struct os_android_options {
   simple_mtx_t mtx;
   os_android_property_get get;
   /* From option name to value, which is NULL if there is no such property. */
   struct hash_table *values;
};

#define OS_ANDROID_OPTIONS_INITIALIZER(get) \
   { SIMPLE_MTX_INITIALIZER, get, NULL }

/**
 * Get an option value from android's property system.
 *
 * Properties are only looked up the first time, whether they exist or not:
 * Android logs an error each time an app looks for one it has no access to, and
 * some options are read for every shader. So changes to a property take effect
 * when the process is restarted.
 *
 * The returned string is valid as long as \p options.
 */
const char *
os_android_option_get(struct os_android_options *options, const char *name);

/* Forget all values. */
void
os_android_options_fini(struct os_android_options *options);

#ifdef __cplusplus
}
#endif

#endif /* OS_ANDROID_OPTION_H */
