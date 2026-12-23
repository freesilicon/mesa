/*
 * Copyright © 2026 FreeSilicon Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>

#include <map>
#include <string>
#include <thread>
#include <vector>

#include "util/os_android_option.h"

/* Only accessed with the options' mutex held or by a single thread. */
static std::map<std::string, std::string> properties;
static std::vector<std::string> lookups;

static int
get_property(const char *name, char *value)
{
   lookups.push_back(name);
   auto it = properties.find(name);
   if (it == properties.end()) {
      value[0] = '\0';
      return 0;
   }
   return snprintf(value, OS_ANDROID_PROP_VALUE_MAX, "%s", it->second.c_str());
}

class os_android_option : public ::testing::Test {
protected:
   void SetUp() override
   {
      properties.clear();
      lookups.clear();
   }

   void TearDown() override
   {
      os_android_options_fini(&options);
   }

   struct os_android_options options =
      OS_ANDROID_OPTIONS_INITIALIZER(get_property);
};

TEST_F(os_android_option, names)
{
   properties["debug.mesa.extension.override"] = "a";
   properties["vendor.mesa.pvr.debug"] = "b";
   properties["debug.mesa.both"] = "c";
   properties["vendor.mesa.both"] = "d";

   EXPECT_STREQ(os_android_option_get(&options, "MESA_EXTENSION_OVERRIDE"), "a");
   EXPECT_STREQ(os_android_option_get(&options, "PVR_DEBUG"), "b");
   EXPECT_STREQ(os_android_option_get(&options, "MESA_BOTH"), "c");
}

/* This is the usual case, and Android logs an error for each lookup. */
TEST_F(os_android_option, missing_is_looked_up_once)
{
   for (unsigned i = 0; i < 1000; i++)
      EXPECT_EQ(os_android_option_get(&options, "PVR_DEBUG"), nullptr);

   EXPECT_EQ(lookups, (std::vector<std::string>{ "debug.mesa.pvr.debug",
                                                 "vendor.mesa.pvr.debug" }));
}

TEST_F(os_android_option, value_is_looked_up_once)
{
   properties["debug.mesa.pvr.debug"] = "cs";

   const char *value = os_android_option_get(&options, "PVR_DEBUG");
   EXPECT_STREQ(value, "cs");

   /* Other options must not overwrite it. */
   properties["debug.mesa.other"] = "other";
   EXPECT_STREQ(os_android_option_get(&options, "MESA_OTHER"), "other");
   for (unsigned i = 0; i < 1000; i++)
      EXPECT_EQ(os_android_option_get(&options, "PVR_DEBUG"), value);
   EXPECT_STREQ(value, "cs");

   EXPECT_EQ(lookups, (std::vector<std::string>{ "debug.mesa.pvr.debug",
                                                 "debug.mesa.other" }));
}

/* The name may be in memory that is reused. */
TEST_F(os_android_option, name_is_copied)
{
   properties["debug.mesa.a"] = "1";
   char name[] = "MESA_A";
   EXPECT_STREQ(os_android_option_get(&options, name), "1");
   name[5] = 'B';
   EXPECT_EQ(os_android_option_get(&options, name), nullptr);
   EXPECT_STREQ(os_android_option_get(&options, "MESA_A"), "1");
}

TEST_F(os_android_option, long_name)
{
   const std::string name(1000, 'A');
   EXPECT_EQ(os_android_option_get(&options, name.c_str()), nullptr);
   ASSERT_EQ(lookups.size(), 2u);
   for (const std::string &lookup : lookups)
      EXPECT_EQ(lookup.size(), 127u);
}

TEST_F(os_android_option, threads)
{
   properties["debug.mesa.pvr.debug"] = "cs";

   std::vector<std::thread> threads;
   for (unsigned t = 0; t < 8; t++) {
      threads.emplace_back([this] {
         for (unsigned i = 0; i < 1000; i++) {
            EXPECT_STREQ(os_android_option_get(&options, "PVR_DEBUG"), "cs");
            EXPECT_EQ(os_android_option_get(&options, "MESA_OTHER"), nullptr);
         }
      });
   }
   for (std::thread &thread : threads)
      thread.join();

   EXPECT_EQ(lookups.size(), 3u);
}
