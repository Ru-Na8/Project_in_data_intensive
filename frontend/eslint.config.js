import js from '@eslint/js'
import pluginVue from 'eslint-plugin-vue'
import pluginVitest from '@vitest/eslint-plugin'
import pluginPlaywright from 'eslint-plugin-playwright'
import skipFormatting from '@vue/eslint-config-prettier/skip-formatting'
import pluginUnicorn from 'eslint-plugin-unicorn'

export default [
  {
    name: 'app/files-to-lint',
    files: ['**/*.{js,mjs,jsx,vue}'],
  },
  {
    name: 'app/files-to-ignore',
    ignores: ['**/dist/**', '**/dist-ssr/**', '**/coverage/**'],
  },

  // Base configurations
  js.configs.recommended,
  ...pluginVue.configs['flat/essential'],

  // Naming conventions
  {
    plugins: {
      unicorn: pluginUnicorn,
    },
    rules: {
      // Component naming in Vue templates
      'vue/component-name-in-template-casing': [
        'error',
        'PascalCase',
        { ignores: ['/^router-/', '/^i-/'] },
      ],

      // Variable/function naming 
      camelcase: [
        'error',
        {
          properties: 'never',
          ignoreDestructuring: true,
          ignoreImports: true,
        },
      ],
    },
  },

  // Overrides for specific file types
  {
    files: ['**/*.vue'],
    rules: {
      'unicorn/filename-case': ['error', { case: 'pascalCase' }],
    },
  },
  {
    files: ['**/*.js'],
    rules: {
      'unicorn/filename-case': ['error', { case: 'camelCase' }],
    },
  },

  // Test configurations
  {
    ...pluginVitest.configs.recommended,
    files: ['src/**/__tests__/*'],
    rules: {
      'vitest/valid-title': [
        'error',
        {
          mustMatch: {
            test: '^should\\s.+\\swhen\\s.+$',
            describe: '^\\w+\\s\\(\\w+\\)$',
          },
        },
      ],
    },
  },
  {
    ...pluginPlaywright.configs['flat/recommended'],
    files: ['e2e/**/*.{test,spec}.{js,ts,jsx,tsx}'],
    rules: {
      'playwright/prefer-web-first-assertions': 'off',
      'playwright/no-conditional-in-test': 'off',
    },
  },

  // Formatting
  skipFormatting,
]
