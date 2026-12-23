/*
 * Copyright © 2026 FreeSilicon Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include "os_android_option.h"

#include <ctype.h>
#include <stdio.h>
#include <string.h>

#include "detect_os.h"
#include "hash_table.h"
#include "macros.h"
#include "ralloc.h"

/* In Android 26+ there is no restriction on the length of the name for a
 * property. This is large enough to support all property names.
 */
#if DETECT_OS_ANDROID && ANDROID_API_LEVEL < 26
#include <sys/system_properties.h>
#define PROPERTY_NAME_MAX PROP_NAME_MAX
#else
#define PROPERTY_NAME_MAX 128
#endif

/**
 * The option name used for getenv is translated into a property name
 * by:
 *
 *  1) convert to lowercase
 *  2) replace '_' with '.'
 *  3) replace "MESA_" or prepend with "mesa."
 *  4) look for "debug.mesa." prefix
 *  5) look for "vendor.mesa." prefix
 *  6) look for "mesa." prefix
 *
 * For example:
 *  - MESA_EXTENSION_OVERRIDE -> mesa.extension.override
 *  - GALLIUM_HUD -> mesa.gallium.hud
 *
 */
static bool
find_property(os_android_property_get get, const char *name, char *value)
{
   /* prefixes to search sorted by preference */
   static const char *const prefixes[] = {
      "debug.",
      "vendor.",
#if DETECT_OS_ANDROID && ANDROID_API_LEVEL < 33
      /* Before Android T, non-prefixed sysprops were allowed */
      "",
#endif
   };

   char key[PROPERTY_NAME_MAX];
   /* add "mesa." prefix if necessary: */
   snprintf(key, sizeof(key), "%s%s",
            strncmp(name, "MESA_", 5) ? "mesa." : "", name);
   for (char *c = key; *c; c++)
      *c = *c == '_' ? '.' : tolower((unsigned char)*c);

   for (unsigned i = 0; i < ARRAY_SIZE(prefixes); i++) {
      char full_key[PROPERTY_NAME_MAX + 8];
      snprintf(full_key, sizeof(full_key), "%s%s", prefixes[i], key);
      full_key[PROPERTY_NAME_MAX - 1] = '\0';
      if (get(full_key, value) > 0)
         return true;
   }
   return false;
}

const char *
os_android_option_get(struct os_android_options *options, const char *name)
{
   const char *value = NULL;

   simple_mtx_lock(&options->mtx);

   if (!options->values) {
      options->values = _mesa_hash_table_create(NULL, _mesa_hash_string,
                                                _mesa_key_string_equal);
      if (!options->values)
         goto out;
   }

   struct hash_entry *entry = _mesa_hash_table_search(options->values, name);
   if (!entry) {
      char buf[OS_ANDROID_PROP_VALUE_MAX] = "";
      char *found = NULL;
      if (find_property(options->get, name, buf))
         found = ralloc_strdup(options->values, buf);

      char *key = ralloc_strdup(options->values, name);
      if (key)
         entry = _mesa_hash_table_insert(options->values, key, found);
   }
   if (entry)
      value = entry->data;

out:
   simple_mtx_unlock(&options->mtx);
   return value;
}

void
os_android_options_fini(struct os_android_options *options)
{
   _mesa_hash_table_destroy(options->values, NULL);
   options->values = NULL;
}
