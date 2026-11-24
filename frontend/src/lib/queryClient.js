import { QueryClient } from '@tanstack/react-query';

/**
 * Shared React Query client for the app.
 * Dashboard payloads are stable enough that we refetch after mutations, not on focus.
 */
export const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 5 * 60 * 1000,
      gcTime: 45 * 60 * 1000,
      retry: 1,
      refetchOnWindowFocus: false,
      refetchOnReconnect: true,
    },
  },
});
