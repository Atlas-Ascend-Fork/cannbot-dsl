/*
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of
* CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
  */
import DefaultTheme from 'vitepress/theme'
import { h } from 'vue'
import './custom.css'
import './release-notes.css'
import './learning-path.css'
import './doc-callouts.css'
import './guide.css'
import SidebarTitleToggle from './SidebarTitleToggle.vue'
import GuideFragmentRedirect from './GuideFragmentRedirect.vue'

export default {
  extends: DefaultTheme,
  Layout() {
    return h(DefaultTheme.Layout, null, {
      'layout-bottom': () => [h(SidebarTitleToggle), h(GuideFragmentRedirect)],
    })
  },
}
