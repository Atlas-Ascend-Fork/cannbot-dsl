<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->
<script setup lang="ts">
import { nextTick, onMounted, onUnmounted, watch } from 'vue'
import { useRoute, withBase } from 'vitepress'
import { guideComputeFragments } from '../guide-compute-fragments'

const route = useRoute()

function redirectFragment() {
  const name = location.pathname.split('/').pop()?.replace(/\.html$/, '') || ''
  if (!location.hash || !guideComputeFragments[name]) return
  let fragment: string
  try { fragment = decodeURIComponent(location.hash.slice(1)) } catch { return }
  const target = guideComputeFragments[name][fragment]
  if (!target) return
  const url = new URL(withBase(target), location.origin)
  if (url.pathname === location.pathname && url.hash === location.hash) return
  location.replace(url.href)
}

onMounted(() => {
  redirectFragment()
  window.addEventListener('hashchange', redirectFragment)
})
watch(() => route.path, () => { void nextTick(redirectFragment) })
onUnmounted(() => window.removeEventListener('hashchange', redirectFragment))
</script>

<template><span hidden aria-hidden="true" /></template>
