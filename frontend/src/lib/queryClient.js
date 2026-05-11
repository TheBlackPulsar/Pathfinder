import { QueryClient } from '@tanstack/react-query';

/** Defaults tuned for dashboard/analytics: avoid refetch noise; mutations invalidate explicitly. */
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
