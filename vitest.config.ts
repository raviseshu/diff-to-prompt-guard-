import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    globals: true,
    environment: 'node',
    include: ['test/**/*.test.ts'],
    reporters: 'default',
    // The git integration tests spawn real `git` processes; on Windows those can take
    // several seconds each, well past the 5s default.
    testTimeout: 30000,
    hookTimeout: 30000,
  },
});
